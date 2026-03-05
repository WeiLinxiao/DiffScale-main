"""
Reverse Diffusion Process, i.e. sampling.

Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
import math
from contextlib import contextmanager, nullcontext
import torch
from einops import rearrange
from tqdm import tqdm


@contextmanager
def inference(model, device=0):
    """
    a context manager that ensures the model is running in evaluation mode without any gradients beeing stored and on
    the specified accelerator device

    Args:
        model: a score function (torch.nn.Module)
        device: accelerator for computation
    """
    with torch.no_grad():
        model = model.eval()
        model = model.to(device)
        yield model
        model = model.train()


def select_solver(sampling_mode):
    sampling_mode = sampling_mode.lower()
    if sampling_mode == 'eul_mar':
        return euler_maruyama
    elif sampling_mode in ['pf', 'eul', 'euler']:
        return euler
    elif sampling_mode == 'heun':
        return heun
    raise ValueError(f'unknown sampling mode {sampling_mode}, please choose from: eul, eul_mar, heun')


def sample_batch(model, ts, shape, N=1000, sigma_min=0.002, sigma_max=50, args=[], device=0, kwargs={}, verbose=True,
                 device_type='cuda', precision=torch.float16, mixed_prec=False, sampling_mode='eul_mar'):
    """
    Generates a batch of samples via the ancestral sampling method.

    Args:
        model: the score function (torch.nn.Module)
        ts: a tensor of time values, used as steps in the reverse process
        shape: shape of the the batch of samples
        args: additional arguments for model input
        device: accelerator for computation
        kwargs: additional keyword arguments for model input
        verbose: whether to use tqdm progress bar or not
        sampling_mode: the type of ODE/ SDE solver, choose from {euler, eul_mar, heun}
    Returns:
        a batch of samples
    """
    solver = select_solver(sampling_mode)
    with torch.autocast(device_type=device_type, dtype=precision, enabled=True) if mixed_prec else nullcontext():
        ts = ts.to(device)
        # sample prior x ~ N(0, sigmas_T)
        x = torch.randn(shape).to(device) * ve_schedule(ts[0], sigma_min, sigma_max)
        # obtain samples through the ancestral sampler iteration rule
        iterator = tqdm(ts) if verbose else ts
        for t in iterator:
            t_repeat = t * torch.ones(x.shape[0]).to(device)
            x_mean, x = solver(x, t_repeat, None, N, model, args=args, kwargs=kwargs)
    return x_mean


def sample_from_model(model, ts, args=[], num_samples=10, micro_batch_size=10, shape=(3,32,32), device=0,
                      N=1000, kwargs={}, verbose=False, device_type='cuda', precision=torch.float16, mixed_prec=False,
                      sampling_mode='eul_mar'):
    """
    Args:
        model: the score function (torch.nn.Module)
        ts: a tensor of time values, used as steps in the reverse process
        args: additional arguments for model input
        num_samples: number of samples to generate
        micro_batch_size: the batch size that is used to generate the samples
        shape: shape of the the batch of samples
        device: accelerator for computation
        kwargs: additional keyword arguments for model input
        sampling_mode: the type of ODE/ SDE solver, choose from {euler, eul_mar, heun}
    Returns:
        samples from the reversed diffusion process of the respective model
    """
    with inference(model, device=device) as score_fn:
        # prepare storage
        sample_count = 0
        samples = torch.zeros([num_samples, *shape], dtype=torch.float32)
        # collect samples
        while sample_count < num_samples:
            # determine remaining micro batch size
            bs = min(micro_batch_size, num_samples-sample_count)
            # select inputs
            i, j = sample_count, sample_count+bs
            batch_args = [arg[i:j].to(device) for arg in args]
            batch_kwargs = {k: kwargs[k][i:j].to(device) for k in kwargs.keys()}
            batch_shape = samples[i:j].shape
            # compute new samples and store them
            samples[i:j] = sample_batch(score_fn, ts, batch_shape, N=N, args=batch_args, device=device,
                                        kwargs=batch_kwargs, verbose=verbose, device_type=device_type,
                                        precision=precision, mixed_prec=mixed_prec, sampling_mode=sampling_mode)
            # increase global batch size
            sample_count += bs
    return samples


def ve_schedule(t, sigma_min, sigma_max):
    return sigma_min * (sigma_max / sigma_min) ** t


def euler_maruyama(x, t, _, N, model,sigma_min=0.002, sigma_max=50, args=[], kwargs={}):
    """
    A single step of the Euler-Maruyama sampler method to solve the reverse diffusion process

    Args:
        x: a tensor representing the current state of the diffusion process
        t: a tensor representing the current point in time of the diffusion process
        N: number of time steps that induces dt
        model: the score function (torch.nn.Module)
        args: additional arguments for model input
        kwargs: additional keyword arguments for model input
    Returns:
        x_mean, x: the mean of the reverse step and the next state
    """
    sigma = ve_schedule(t, sigma_min, sigma_max)
    # deriving diffusion
    diffusion = sigma * math.sqrt(2 * (math.log(sigma_max) - math.log(sigma_min)))
    diffusion = rearrange(diffusion.squeeze(), 'N ->  N 1 1 1')
    # deriving drift
    score = model(x, t, *args, **kwargs) / rearrange(sigma.squeeze(), 'N -> N 1 1 1')
    drift = diffusion**2 * score
    # establishing dt & dw
    dt = 1/N  # NOTE: timesteps are allways in [0, 1]
    z = torch.randn_like(x)
    dw = math.sqrt(dt) * z
    # mean prediction and input for next step
    x_mean = x - drift * dt
    x = x_mean + diffusion * dw
    return x_mean, x


def euler(x, t, _, N, model, sigma_min=0.002, sigma_max=50, args=[], kwargs={}):
    """
    A single step of the PF (Euler) sampler method to solve the reverse diffusion process

    Args:
        x: a tensor representing the current state of the diffusion process
        t: a tensor representing the current point in time of the diffusion process
        N: number of time steps that induces dt
        model: the score function (torch.nn.Module)
        args: additional arguments for model input
        kwargs: additional keyword arguments for model input
    Returns:
        x_mean, x: the mean of the reverse step and the next state
    """
    sigma = ve_schedule(t, sigma_min, sigma_max)
    # deriving diffusion
    diffusion = sigma * math.sqrt(2 * (math.log(sigma_max) - math.log(sigma_min)))
    diffusion = rearrange(diffusion.squeeze(), 'N ->  N 1 1 1')
    # deriving drift
    score = model(x, t, *args, **kwargs) / rearrange(sigma.squeeze(), 'N -> N 1 1 1')
    drift = diffusion**2 * score
    # establishing dt & dw
    dt = 1/N  # NOTE: timesteps are allways in [0, 1]
    # mean prediction and input for next step
    x_mean = x - drift * dt
    return x_mean, x_mean


def heun(x, t, _, N, model, sigma_min=0.002, sigma_max=50, args=[], kwargs={}):
    """
    A single step of the Heun 2nd Order sampling method to solve the reverse diffusion process

    Args:
        x: a tensor representing the current state of the diffusion process
        t: a tensor representing the current point in time of the diffusion process
        N: number of time steps that induces dt
        model: the score function (torch.nn.Module)
        args: additional arguments for model input
        kwargs: additional keyword arguments for model input
    Returns:
        x_mean, x: the mean of the reverse step and the next state
    """
    sigma = ve_schedule(t, sigma_min, sigma_max)
    diffusion = sigma * math.sqrt(2 * (math.log(sigma_max) - math.log(sigma_min)))
    diffusion = rearrange(diffusion.squeeze(), 'N ->  N 1 1 1')
    score = model(x, t, *args, **kwargs) / rearrange(sigma.squeeze(), 'N -> N 1 1 1')
    drift = diffusion**2 * score
    
    dt = 1 / N
    z = torch.randn_like(x)
    dw = math.sqrt(dt) * z

    # Euler step (prediction)
    x_euler = x - drift * dt + diffusion * dw

    # Compute score at predicted state
    score_euler = model(x_euler, t, *args, **kwargs) / rearrange(sigma.squeeze(), 'N -> N 1 1 1')
    drift_euler = diffusion**2 * score_euler

    # Corrector step
    x_mean = x - (0.5 * (drift + drift_euler)) * dt
    x = x_mean + diffusion * dw

    return x_mean, x
