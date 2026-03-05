"""
Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
from contextlib import nullcontext
import math
import numpy as np
import os
import torch
from torch.optim import AdamW
import time
from tqdm import tqdm
from datetime import timedelta
from functools import partial
from einops import rearrange
# own libs
import data
import model_zoo
import args_parsing
import dist_util
import log_util
from diffusion_framework.sampling_util import sample_from_model


def ve_schedule(t, sigma_min, sigma_max):
    return sigma_min * (sigma_max / sigma_min) ** t


def loss_fn(model, x, noise, sigma, ts, *args, sigma_data=0.5, c_huber=None, img_dims=[64,64],
            precision=torch.bfloat16, device_type='cuda', scaler=None, **kwargs):
    """
    score-based loss (no likelihood weighting)

    Args:
        model: a score function (torch.nn.Module)
        x: input at some point in the diffusion process
        noise: structure of noise that was added (sampled from N(0, 1))
        sigma: std of respective noise (scaling of noise)
        args: additional arguments for model input
        sigma_data: hyper-parameter from elucidating, typically 0.5
        kwargs: additional keyword arguments for model input
    Returns:
        The MSE of diffusion losses
    """
    # default huber constant (formula from: https://arxiv.org/abs/2310.14189)
    if c_huber is None:
        c_huber = 0.00054 * math.sqrt(np.prod(img_dims))
    # mixed precision training
    mixed_prec = precision in [torch.float16, torch.bfloat16] and scaler is not None
    with torch.autocast(device_type=device_type, dtype=precision, enabled=True) if mixed_prec else nullcontext():
        score = model(x, ts, *args, **kwargs)
        # NOTE: if we consider the difference here, we technically should substract during sampling too
        se = (noise.to(score.device)-score)**2
        l = torch.sqrt(se + c_huber**2)  - c_huber
        l = l.mean()
    # scale loss if mixed precision
    l_scaled = scaler.scale(l) if mixed_prec else l
    l_scaled.backward()
    return l


def sample(targets, **kwargs):
    smpls = sample_from_model(**kwargs)
    return smpls


def train_diffusion(model, opt, dloader, iters, batch_size, logger=None, save_fn=None, ema=None,
                    sigma_range=[0.01, 50], progbar=False, sigma_N=1/3, log_hardware_stats=True, N=1000, mixed_prec=True,
                    precision=torch.bfloat16, sampling_mode='eul_mar'):
    """
    This is an efficient and functional implementation of the training loop for diffusion models.

    Args:
        model: a score function (torch.nn.Module)
        opt: optimizer of model
        dloader: dataloader for x_0 and conditioning inputs
        iters: number of steps to take during training
        batch_size: glbatch_size (after accumulating gradients)
        logger: (optional) logger (see log_util.py)
        save_fn: (optional) a method to save the model, that takes a step.
        sigma_range: std range of the diffusion process
    Returns:
        the trained model
    """
    # FP16 scaler
    scaler = torch.cuda.amp.GradScaler() if mixed_prec else None
    def __forw_backw(x_t, noise, sigma, ts, *condition_args, **condition_kwargs):
        l = loss_fn(model, x_t, noise, sigma, ts, *condition_args, scaler=scaler, precision=precision,
                    **condition_kwargs)
        return l
    print(f'training {iters} steps')
    # setup training loop
    global_step = 0      # global optimization step counter
    micro_batch_tmp = 0  # size of the accumulated micro-batches
    batch_losses = []    # losses of the microbatches
    # sigma sampler
    TS = torch.linspace(1, 0, N)
    sigma_min, sigma_max = sigma_range
    # pdf is needed for sampling, cdf is needed for finding the right minimum t
    # progress bar in stdout, if specified
    if progbar:
        pbar = tqdm(total=iters)
    # training loop
    opt.zero_grad()
    t_start = time.time()
    while global_step < iters:
        for x_0, *condition_args in dloader:
            # number of samples in batch
            N = x_0.shape[0]
            # forward process
            ts = torch.rand(N)
            sigma = ve_schedule(ts, sigma_min, sigma_max)
            noise = torch.randn_like(x_0)
            x_t = x_0 + rearrange(sigma, 'N -> N 1 1 1') * noise
            # reverse process & calculate loss
            with model.no_sync() if batch_size - micro_batch_tmp > 0 else nullcontext():  # no unneeded sync
                l = __forw_backw(x_t, noise, sigma, ts, *condition_args)
            # keep track of batch losses for logging
            batch_losses.append(l.detach())
            # update micro-batch size
            micro_batch_tmp += N
            # optimizer step
            if batch_size - micro_batch_tmp <= 0:
                if mixed_prec:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad()
                if ema is not None:
                    ema.update()
                micro_batch_tmp = 0
                global_step += 1
                # logging
                if logger is not None:
                    if global_step % logger.log_interval == 0:
                        logger.log_scalar('step', global_step, step=global_step)
                        logger.log_scalar('loss', torch.mean(torch.stack(batch_losses)), step=global_step)
                        # TODO propper sampling and logging here!!!
                        lead_times = condition_args[-2][:10].detach().cpu().numpy().squeeze() * 46
                        sorting = np.argsort(lead_times)
                        lead_times = lead_times[sorting]
                        sample_fn = partial(sample, targets=x_0[:10][sorting], model=model if ema is None else ema, 
                                            ts=TS, N=N,
                                            args=[carg[:10][sorting] for carg in condition_args], num_samples=10,
                                            micro_batch_size=10, shape=x_0.shape[1:], device=0, kwargs={}, 
                                            sampling_mode=sampling_mode)
                        caption= 'lead times: ' + ', '.join(map(lambda c: str(int(c)), lead_times))
                        logger.log_samples(sample_fn, name_suffix=' original diffusion model', caption=caption)
                        logger.log_samples(lambda : x_0[:10][sorting], name_suffix=' targets', caption=caption)
                        cond_inp = condition_args[0][:10,-1] #.mean(dim=1, keepdim=True)
                        logger.log_samples(lambda : cond_inp[:,None,:,:][sorting], name_suffix=' input mean', caption=caption)
                        # END TODO
                        if (100*(global_step/iters)) % 10.0 == 0:
                            print(f'finished {100*(global_step/iters)}%', flush=True)
                        batch_losses = []
                if progbar:
                    pbar.update()
                # saving
                save_fn(global_step)
            # stopping criteria
            if global_step >= iters:
                break
    # finish training and notify
    t_end = time.time()
    if logger is not None:
        print(f'time spent training: {timedelta(seconds=t_end-t_start)}')
    # return trained model
    return model
