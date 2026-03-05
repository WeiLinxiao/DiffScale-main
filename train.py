r"""
This module provides the training script


Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
import numpy as np
import os
import torch
from torch.optim import RAdam
import time
from tqdm import tqdm
from datetime import timedelta
from functools import partial
# own libs
from ema import get_ema
import data
import model_zoo
import dist_util
import log_util
from diffusion_framework import train_diffusion
from diffusion_framework.sampling_util import sample_from_model
import args_parsing


# small speed-up
torch.backends.cudnn.benchmark = True


def get_trainer(**kwargs):
    """
    Args:
        kwargs: dictionary of argument-line parameters (see args_parsing.py)
    Returns:
        Trainer object for the training script
    """
    trainer = Trainer(**kwargs)
    trainer.load(**kwargs)
    return trainer


class DDPDummy(torch.nn.Module):

    def __init__(self, model):
        super().__init__()
        self.module = model

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)


class Trainer:

    def __init__(self, model, world_size=None, opt=None, rank=None, port=12345, pth_out='./',
                 **kwargs):
        """
        Args:
            model: a torch.nn.Module
            world_size: number of (multi-gpu) processes
            opt: optimizer
            rank: assigned process rank
            port: port for DDP communication
            pth_out: pth for output-files
            kwargs: additional hyper-parameters for training (see args_parsing.py)
        """
        if port is not None:
            print(f'[TRAINER] created trainer with rank {rank}', flush=True)
        # hyper-parameters
        self.__kwargs = kwargs
        self.__kwargs['pth_out'] = pth_out
        # multi-gpu params
        self.rank = rank if rank is not None else 0
        self.world_size = world_size if world_size is not None else torch.cuda.device_count()
        #tariner.
        if port is not None:
            dist_util.setup(rank=self.rank, world_size=world_size, port=port)
        # logging on rank 0
        self.dset = data.load_dset(**self.__kwargs)
        self.logger = log_util.get_logger(rank=rank, **kwargs) if rank == 0 else None
        # DDP model
        #model = torch.compile(model, fullgraph=True)
        self.model = dist_util.wrap_model(model, rank=rank) if port is not None else DDPDummy(model)
        self.ema = get_ema(self.model, update_every=2, update_after_step=10000, beta=0.999) if rank==0 else None
        self.opt = opt if opt is not None else self.__default_opt(**kwargs)
        if port is not None:
            print(f'[TRAINER] rank {rank}: init done', flush=True)
        print('output will be written to ', self.__kwargs['pth_out'])

    def __default_opt(self, lr=1e-4, **kwargs):
        """defaults to the trusty AdamW optimizer"""
        return RAdam(self.model.parameters(), lr=lr, weight_decay=0.0)

    def save(self, pth_out, step=None, **kwargs):
        """
        Saves a checkpoint (dict) containing the following keys and values
        +----------------------+----------------------------------+
        | key                  | value                            |
        +----------------------+----------------------------------+
        | model_state_dict     | state-dict of the model          |
        | optimizer_state_dict | state_dict of the optimizer      |
        | hyper_parameters     | hyper-parameters of the training |
        +----------------------+----------------------------------+

        Args:
            pth_out: path to write the checkpoint to, path will be created if it does not exist
            kwargs: (redundant) place-holder for duck-typing
        """
        # path-sanity
        dir_out = os.path.dirname(pth_out)
        fname_out = os.path.basename(pth_out)
        if step is not None:
            fname_out = f'step{step}_{fname_out}'
        save_pth = os.path.join(dir_out, fname_out)
        if not os.path.isdir(dir_out):
            os.makedirs(dir_out)
        # saving model weights
        sd_model = self.model.state_dict()
        # saving ema weights
        sd_ema = self.ema.state_dict()
        # saving optimizer configuration
        sd_opt = self.opt.state_dict()
        # saving the training-hyperparamters to continue training from the checkpoint
        hparams = self.__kwargs
        ckpt = {'model_state_dict': sd_model, 'ema_state_dict': sd_ema,
                'optimizer_state_dict': sd_opt, 'hyper_parameters': self.__kwargs}
        torch.save(ckpt, save_pth)
        # notify the successfull saving of the checkpoint
        if self.rank == 0 or self.rank is None:
            print(f'{f"[STEP {step}] " if step is not None else ""}saved to {save_pth}', flush=True)

    def load(self, pth_in, **kwargs):
        """
        Loads a checkpoint (dict), expecting the following keys and values
        +----------------------+----------------------------------+
        | key                  | value                            |
        +----------------------+----------------------------------+
        | model_state_dict     | state-dict of the model          |
        | optimizer_state_dict | state_dict of the optimizer      |
        | hyper_parameters     | hyper-parameters of the training |
        +----------------------+----------------------------------+

        Args:
            pth_in: path to the checkpoint, nothing happens if the path does not exist
            kwargs: (redundant) place-holder for duck-typing
        """
        if pth_in is None:
            return None
        if os.path.isfile(pth_in):
            ckpt = torch.load(pth_in)
            # loading model weights
            self.model.load_state_dict(ckpt['model_state_dict'])
            # loading ema weights
            self.ema.load_state_dict(ckpt['ema_state_dict'])
            # loading optimizer configuration
            self.opt.load_state_dict(ckpt['optimizer_state_dict'])
            # notify the successfull loading of the checkpoint
            if self.rank == 0 or self.rank is None:
                print(f'loaded from {pth_in}', flush=True)

    def train(self):
        """This is the main training loop based on the hyper-parameters this trainer was initialized with"""
        # global batch size
        batch_size = self.__kwargs['batch_size']
        # number of training steps
        iters = self.__kwargs['num_training_steps']
        # save every save_interval steps
        save_interval = self.__kwargs['save_interval']
        pth_out = self.__kwargs['pth_out']
        print('output path', pth_out)
        if self.rank == 0:
            save_fn = lambda step: self.save(pth_out, step=step) if step % save_interval == 0 else None
        else:
            save_fn = lambda step: None
        # setup dataloader
        micro_batch_size = self.__kwargs['micro_batch_size']
        dloader = dist_util.get_dataloader(self.dset, self.world_size, self.rank, **self.__kwargs)
        # sampling
        #sampling_mode = self.__kwargs['sampling_mode']
        #sigma_N=self.__kwargs['sigma_N']
        # progress bar in terminal
        use_pbar = self.__kwargs['progbar']
        precision = self.__kwargs['precision']
        sampling_mode= self.__kwargs['sampling_mode']
        # train the model
        return train_diffusion(self.model, self.opt, dloader, iters, batch_size, ema=self.ema,
                               logger=self.logger, save_fn=save_fn, progbar=use_pbar, precision=precision,
                               sampling_mode=sampling_mode)


def run_hparams(rank, model=None, **hparams):
    """
    This method runs the training process on an assigned process rank

    Args:
        rank: assigned process rank
        model: a torch.nn.Module
        hparams: additional training hyper-paramters (see args_parsing.py)
    Returns:
        if the process rank is 0: the trained model, else: None
    """
    trainer = get_trainer(model=model, rank=rank, **hparams)
    model = trainer.train()
    # saving model after training is completed
    #if rank is None or rank == 0:
    #    trainer.save(hparams['pth_out'])
    return model if (rank is None or rank == 0) else None


if __name__ == '__main__':
    # args parsing
    args = args_parsing.parser().parse_args()
    # arch selection
    model = model_zoo.get_model(**vars(args))
    print(model_zoo.param_table([model], [args.arch]), flush=True)
    # training setup
    world_size = torch.cuda.device_count()
    print('\033[94m' + f'[WORLD SIZE] {world_size}' + '\033[0m', flush=True)
    # run training
    kwargs = vars(args)
    kwargs['model'] = model
    kwargs['world_size'] = world_size
    kwargs['port'] = dist_util.find_free_port()
    dist_util.run(run_hparams, world_size, args=[], kwargs=kwargs)
