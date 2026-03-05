"""
Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
from ema.ema import EMA


def get_ema(net, update_every=1, update_after_step=1000, beta=0.9999):
    """
    Args:
        net: some torch.nn.Module with learnable parameters
        update_every: how often to actually update, to save on compute (updates every <update_every>th .update() call)
        update_after_step: only after this number of .update() calls will it start updating
        beta: exponential moving average factor
    Returns:
        EMA model, call .update() on the EMA model after every optimizer step
    """
    ema = EMA(net, beta=beta, update_after_step=update_after_step, update_every=update_every)
    net.train()
    return ema
