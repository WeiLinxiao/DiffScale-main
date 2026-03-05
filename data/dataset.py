r"""
Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
from data.diffscale_data import DataDiffScale, TestDataDiffScale


def load_dset(root='dataset', train_dset=True, wheather_priors=True, inputs=True, dset_mode='normal',
              **kwargs):
    print('wheather_priors', wheather_priors)
    # otherwise raise
    if dset_mode == 'normal':
        dset = DataDiffScale(root=root, train=train_dset, wheather_priors=wheather_priors, inputs=inputs)
    else:
        dset = TestDataDiffScale(root=root, train=train_dset, wheather_priors=wheather_priors, inputs=inputs)
    return dset
