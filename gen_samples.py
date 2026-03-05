r"""
This script can be used to generate samples:

>>> python gen_samples.py --pth_in path_to_model.ckpt --batch_size=512


Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
import pickle as pkl
import os
from collections import defaultdict
from tqdm import tqdm
import numpy as np
import torch
from torchvision.transforms import functional as F_trafo
#
from train import get_trainer
import dist_util
import model_zoo
import args_parsing
import diffusion_framework.sampling_util
from diffusion_framework.sampling_util import sample_from_model


def down_sample(img, scale):
    if not isinstance(img, torch.Tensor):
        img = torch.from_numpy(img)
    new_shape = (np.array(img.shape[-2:])[None,:] // np.array(scale)[:,None]).astype(int)
    img = [F_trafo.resize(i, tuple(shape), interpolation=F_trafo.InterpolationMode.BICUBIC)
           for i, shape in zip(img, new_shape)]
    img = torch.stack([F_trafo.resize(i, [64, 64], interpolation=F_trafo.InterpolationMode.NEAREST)
                       for i in img])
    return img


def preprocess_x(x, lead_time, size=64):
    shape = [size, size]
    x = x[torch.arange(x.shape[0]), lead_time.long()] #.squeeze()
    x = x.mean(dim=1)
    x = torch.stack([F_trafo.resize(x_i, shape, interpolation=F_trafo.InterpolationMode.NEAREST)
                     for x_i in x])
    return x


def scaling_bins(num_samples, s=[1,2,3,4]):
    return torch.from_numpy(np.vstack([np.ones(num_samples) * i for i in s])).type(torch.float32)


def select_sampling_setup(N, mode='debug'):
    lead_times = torch.stack([torch.ones(N, dtype=torch.int64) * t
                              for t in range(46)])
    if mode == 'debug':
        # lead_times = leadtime_weekly_bins(num_samples=N, T_max=46)[:2]
        scaling_factors = scaling_bins(num_samples=N, s=[3,4])
    else:
        # lead_times = leadtime_weekly_bins(num_samples=N, T_max=46)
        scaling_factors = scaling_bins(num_samples=N, s=[1,2,3,4])
    return lead_times, scaling_factors


def sample(model, X, prior, mode='debug', steps=1000, batch_size=1000, num_ensemble=10, s_max=4, lead_max=46, device='cuda',
           device_type='cuda', precision=torch.float16, sampling_mode='eul_mar'):
    model = model.eval()
    prior = torch.stack([F_trafo.resize(torch.from_numpy(x_i).type(torch.float32), [64,64],
                                        interpolation=F_trafo.InterpolationMode.NEAREST)
                         for x_i in prior])
    TS = torch.linspace(1, 0, steps)
    N = len(X)
    E = 10
    lead_times, scaling_factors = select_sampling_setup(N, mode)
    grid_samples = np.zeros([len(scaling_factors), len(lead_times), E, N, 64, 64])
    for s, scalings in enumerate(scaling_factors):
        for l, leads in enumerate(lead_times):
            k = 0
            results = []
            pbar = tqdm(total=N, colour='green',
                        desc=f'scale {s+1}/{len(scaling_factors)} | leadtime {l+1}/{len(lead_times)}')
            while k < N:
                # batch_size
                _bs = min(N-k, batch_size)
                # inputs (lr-img, priors etc.) for all lead-times & scale (shape B x L x E x C x H x W)
                x = torch.from_numpy(X[k:k+batch_size]).type(torch.float32)
                # lead times and scaling factors scaled to [0,1]
                lt = leads[k:k+batch_size] / lead_max
                sc = scalings[k:k+batch_size] / s_max
                # static prior
                pr = prior[None,:].repeat(_bs, 1, 1, 1)
                # select lead time & Mean over ensemble inputs (shape B x C x H x W)
                x = preprocess_x(x, leads[k:k+batch_size])
                # arguments in the correct ordering
                args = [x, pr, lt[:,None], sc[:,None]]
                # placeholder for generated samples
                samples = np.zeros([num_ensemble, _bs, 1, 64, 64])
                # generate samples
                with torch.no_grad():
                    iter_embls = tqdm(list(range(num_ensemble)), colour='blue', desc='10 predictions')
                    # repeat sampling multiple times
                    for i in iter_embls:
                        samples[i] = sample_from_model(model=model, ts=TS, N=len(TS), args=args, num_samples=_bs,
                                                       micro_batch_size=_bs, shape=[1, 64, 64], device=device,
                                                       verbose=False, device_type=device_type, precision=precision,
                                                       sampling_mode=sampling_mode,
                                                       mixed_prec=(precision != torch.float32)).cpu().numpy()
                results.append(samples)
                k += _bs
                pbar.update(_bs)
            results = np.concatenate(results, axis=1)
            grid_samples[s,l] = results.squeeze()
    return grid_samples, lead_times, scaling_factors


def run_hparams(sample_steps=1000,rank=0, model=None, debug=False, batch_size=512, use_ema=True, wheather_priors=True,
                inputs=True, sampling_mode='eul_mar', **hparams):
    hparams['train_dset'] = False
    trainer = get_trainer(model=model, rank=rank, wheather_priors=wheather_priors, **hparams)
    # select model
    model = trainer.ema if use_ema else trainer.model
    # select inputs
    dataset = trainer.dset
    if wheather_priors and inputs:
        X = dataset.X
    elif wheather_priors and not inputs:
        X = dataset.X[:,:,:,:-1]
    elif not wheather_priors and inputs:
        X = dataset.X[:,:,:,-1:]
    else:
        raise ValueError('select at least one input source')
    Y = dataset.Y
    #X = X[:32]
    #Y = Y[:32]
    N = len(X)
    # generate samples
    grid_samples, lead_times, scaling_factors = sample(model, X, dataset.prior, steps=sample_steps,mode='debug' if debug else '',
                                                       sampling_mode=sampling_mode,
                                                       batch_size=batch_size)   # shape S x L x E x N x H x W
    # reconstruct inputs and targets
    inputs = torch.stack([torch.from_numpy(X)[torch.arange(N), l.long(), :, -1].permute(1,0,2,3)
                          for l in lead_times])[None,:]                         # shape 1 x L x E x N x H x W
    targets = torch.stack([torch.from_numpy(Y)[torch.arange(N), l.long()]
                           for l in lead_times])
    targets = torch.stack([down_sample(targets, s)
                           for s in scaling_factors])
    targets = targets.permute(0,1,3,2,4,5)                                      # shape S x L x 1 x N x H x W
    return grid_samples, inputs, targets, lead_times, scaling_factors


def seed_all():
    import random
    random.seed(0)
    import numpy as np
    np.random.seed(0)
    import torch
    torch.manual_seed(0)


if __name__ == '__main__':
    seed_all()
    # args parsing
    args = args_parsing.parser().parse_args()
    # arch selection
    model = model_zoo.get_model(**vars(args))
    print(model_zoo.param_table([model], [args.arch]), flush=True)
    # gen samples
    kwargs = vars(args)
    kwargs['model'] = model
    kwargs['port'] = None  # setting port to None disabled DDP
    gen_data, inputs, targets, lead_times, scaling_factors = run_hparams(**kwargs)
    # save
    if not os.path.isdir(args.pth_out):
        os.makedirs(args.pth_out)
    with open(os.path.join(args.pth_out, 'generated_data.pkl'), 'wb') as f:
        pkl.dump(gen_data, f)
    with open(os.path.join(args.pth_out, 'scaling_factors.pkl'), 'wb') as f:
        pkl.dump(scaling_factors, f)
    with open(os.path.join(args.pth_out, 'lead_times.pkl'), 'wb') as f:
        pkl.dump(lead_times, f)
    with open(os.path.join(args.pth_out, 'targets.pkl'), 'wb') as f:
        pkl.dump(targets, f)
    with open(os.path.join(args.pth_out, 'inputs.pkl'), 'wb') as f:
        pkl.dump(inputs, f)
