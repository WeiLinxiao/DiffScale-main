r"""
Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
import math
import torch
from torch import nn


def param_count(model):
    """
    Args:
        model: a torch.nn.Module
    Returns:
        a string representation of the number of learnable parameters in the model
    """
    # there is no need to read into this function
    if model is None:
        return '0'
    def __readable(n):
        abbrv = {'T': int(1e12), 'B':int(1e9), 'M':int(1e6), 'K':int(1e3), ' ': 1}
        for k in 'TBMK ':  # abbrv.: trillion, billion, million, thousand
            if int(n / abbrv[k]) > 0:
                return f'{round(n / abbrv[k], 2)}{k}'
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return __readable(total_params)


def param_table(modules, names):
    """
    Args:
        modules: a list of torch.nn.Module objects
        names: a list of names for the respective modules
    Returns:
        a string representation (table) of the number of learnable parameters in the respective modules
    """
    # there is no need to read into this function
    sizes = [param_count(m) for m in modules]
    max_name_width = max([len(nm) for nm in names])
    max_size_width = max([len(sz) for sz in sizes])
    table = f'+----{"-"*max_name_width}----{"-"*max_size_width}----+\n'
    half = (max_name_width+max_size_width)/2
    centr_l, centr_r = int(half), int(half) + int((half % 1.0) > 0)
    table += f'| {" "*centr_l}Parameters{" "*centr_r} |\n'
    table += f'+----{"-"*max_name_width}----{"-"*max_size_width}----+\n'
    for nm, sz in zip(names, sizes):
        table += f'|    {nm}{" "*(max_name_width-len(nm))}    {sz}{" "*(max_size_width-len(sz))}    |\n'
    table += f'+----{"-"*max_name_width}----{"-"*max_size_width}----+'
    return table


def rescaled_t(sigmas):
    """
    Args:
        sigmas: std of the added noise in the diffusion process
    Returns:
        rescaled sigmas, that populate the frequency space more efficiently
    """
    return 1000 * 0.25 * torch.log(sigmas + 1e-44)


def one_hot_encoding(y, num_classes, device='cpu'):
    """
    Args:
        y: tensor containing classes as integers
        num_classes: total number of classes
        device: assigned device
    Returns:
        one-hot encodings for respective classes
    """
    y = y.squeeze()
    emb = torch.zeros(y.shape[0], num_classes).to(device)
    emb[[torch.arange(y.shape[0]), y]] = 1
    return emb


def timestep_embedding(timesteps, dim, max_period=10000):
    """
    Create sinusoidal timestep embeddings.

    taken from: https://github.com/openai/consistency_models/blob/main/cm/unet.py
    -- merci

    Args:
        timesteps: a 1-D Tensor of N indices, one per batch element. These may be fractional.
        dim: the dimension of the output.
        max_period: controls the minimum frequency of the embeddings.
    Returns:
        an [N x dim] Tensor of positional embeddings.
    """
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
    ).to(device=timesteps.device)
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding
