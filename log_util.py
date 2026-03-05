r"""
Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
import os
import torch
import matplotlib.pyplot as plt
from collections import defaultdict
import wandb
from torchvision.utils import make_grid
from einops import rearrange


def scale_img_inv(img):
    #return (img + 1) / 2
    stats = img.flatten(start_dim=1)
    img = img - rearrange(stats.amin(dim=1), 'N -> N 1 1 1')
    stats = img.flatten(start_dim=1)
    img = img / rearrange(stats.amax(dim=1), 'N -> N 1 1 1')
    return img




def init_wandb(name, key=None, project='diffscale', entity=None, group=None, dir='./'):
    if os.path.isfile(key):
        with open(key, 'r') as f:
            key = f.readline().strip()
    wandb.login(key=key)
    run = wandb.init(project=project, entity=entity, name=name, group=group, dir=dir)
    return run


def get_logger(log_mode=None, sampling_mode=None, log_interval=0, rank=None, root=None, wandb_key='../wandb_key',
               class_names=[], pth_out='./', job_id='', entity='mspringenberg', **kwargs):
    if not os.path.isdir(pth_out):
        os.makedirs(pth_out)
    if log_mode is None or wandb_key is None:
        return Logger(name=None, log_interval=log_interval)
    elif log_mode == 'wandb':
        return WANDB_Logger(name=job_id, log_interval=log_interval, rank=rank, group=root, wandb_key=wandb_key,
                            class_names=class_names, dir=pth_out, entity=entity)
    else:
        raise NotImplementedError()


class Logger:
    """All loggers should implement the methods of this class"""

    def __init__(self, name=None, log_interval=None, rank=0):
        self.name = name
        self.log_interval = log_interval
        self.rank = rank

    def _condition(self, step):
        if step is None:
            return True
        return int(step) % self.log_interval == 0

    def sample_from_model(self, sample_fn, step=None):
        pass

    def log_scalar(self, *args, **kwargs):
        pass

    def log_samples(self, *args, **kwargs):
        pass


class WANDB_Logger(Logger):
    """"""

    def __init__(self, name, log_interval, rank=0, group=None, wandb_key=None, class_names=None, dir='./', entity=None):
        super().__init__(name, log_interval, rank)
        self.group = group
        if rank == 0:
            init_wandb(name, group=self.group, key=wandb_key, dir=dir, entity=entity)

    def log_scalar(self, key, val, step=None, train=True, update=True):
        if self._condition(step):
            v = val.detach().cpu().numpy() if isinstance(val, torch.Tensor) else val
            log_section = 'train' if train else 'val'
            try:
                wandb.log({log_section: {key: val}})#, commit=update, step=step)
            except:
                print('could not log, but script will continue', flush=True)

    def log_samples(self, sample_fn, step=None, name_suffix='', caption=''):
        if self._condition(step):
            samples = sample_fn()
            #self.log_scalar('sample mean', samples.mean())
            #self.log_scalar('sample std', samples.std())
            samples = scale_img_inv(samples)
            samples = (samples * 255)
            samples = samples.type(torch.uint8)
            cmap = plt.get_cmap('jet')
            samples = samples.detach().cpu().numpy().squeeze()
            samples = cmap(samples)[:,:,:,:3].transpose(0,3,2,1)
            #self.log_scalar('sample mean', samples[:10].mean())
            #self.log_scalar('sample std', samples[:10].std())
            grid = make_grid(torch.from_numpy(samples).transpose(-1, -2), nrow=10)
            grid = grid.detach().cpu().numpy().transpose(1, 2, 0)
            imgs = wandb.Image(grid, caption=caption)
            try:
                wandb.log({f'samples{name_suffix}': imgs})
            except:
                print('could not log, but script will continue', flush=True)
