r"""
Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
from model_zoo.unet import UNetModel as UNetDiffscale


def get_model(arch='unet', dim_in=3, dim_out=1, **kwargs):
    """
    Args:
        arch: name of the architecture
        dim_in: number of input features/ channels
        dim_out: number of output features/ channels
    Returns:
        a new instance of the respective model definition
    """
    if arch.lower() == 'unet-diffscale-big':
        image_size = 64
        D = 128
        channel_mult = [1, 2, 4, 4]
        attn_resolutions = []
        model = UNetDiffscale(image_size=image_size, in_channels=dim_in, model_channels=D, out_channels=dim_out,
                              num_res_blocks=3, attention_resolutions=attn_resolutions, use_scale_shift_norm=True,
                              channel_mult=channel_mult, resblock_updown=True)
    else:
        raise NotImplementedError(f'Unknown model architecture: {arch}.')
    return model
