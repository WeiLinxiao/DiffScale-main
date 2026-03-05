r"""
Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
import os
from argparse import ArgumentParser
from torch import float16, float32, bfloat16


def str2bool(s):
    if isinstance(s, bool):
        return s
    return (s.lower() in ['1', 't', 'true'])


def dtype(s):
    return globals()[s]


def parser():
    """
    This is a minimalistic args-parser, there are many more things that can be played around with for ablation, but
    these are the hyper-parameters that really matter.
    """
    ap = ArgumentParser()
    # dataset
    ap.add_argument('--root', type=str, default='dataset')
    ap.add_argument('--image_size', type=int, default=32)
    ap.add_argument('--train_dset', type=str2bool, default=True)
    ap.add_argument('--wheather_priors', type=str2bool, default=True)
    ap.add_argument('--inputs', type=str2bool, default=True)
    ap.add_argument('--dset_mode', type=str, default='normal')
    # batch size
    ap.add_argument('--batch_size', type=int, default=2048)
    ap.add_argument('--micro_batch_size', type=int, default=128)
    # model architecture
    ap.add_argument('--arch', type=str, default='unet-diffscale-big')
    ap.add_argument('--dim_in', type=int, default=3)
    ap.add_argument('--dim_out', type=int, default=3)
    # training
    ap.add_argument('--num_training_steps', type=int, default=int(3e4))
    ap.add_argument('--precision', type=dtype, default=bfloat16)
    # sampling
    ap.add_argument('--sampling_mode', type=str, default='eul_mar')
    # optimization
    ap.add_argument('--lr', type=float, default=1e-4)
    # logging
    ap.add_argument('--log_mode', type=str, default=None)
    ap.add_argument('--sample_steps', type=int, default=1000)
    ap.add_argument('--save_interval', type=int, default=int(1e4))
    ap.add_argument('--log_interval', type=int, default=int(1e4))
    ap.add_argument('--progbar', type=str2bool, default=False)
    ap.add_argument('--job_id', type=str, default=None)
    # I/O
    ap.add_argument('--pth_in', type=str, default=None)
    ap.add_argument('--pth_out', type=str, default='output/model.ckpt')
    ap.add_argument('--wandb_key', type=str, default=None)
    ap.add_argument('--entity', type=str, default=None)
    # debugging
    ap.add_argument('--debug', type=str2bool, default=False)
    return ap
