r"""
Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
from copy import deepcopy
import numpy as np
from os import path
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as F_trafo

meanX = np.array([[[[[[ 2.8195871e+02]],

          [[ 1.0153579e+03]],

          [[ 2.5533547e+00]],

          [[ 1.2212797e+01]],

          [[ 4.0301555e-01]],

          [[-2.5168359e+00]],

          [[ 5.6957819e+02]],

          [[ 9.2744279e-01]],

          [[ 3.0541736e-01]],

          [[ 3.8131206e+00]]]]]], dtype=np.float32)

meanY = np.array([[[[[3.7477844]]]]], dtype=np.float32)

stdX = np.array([[[[[[ 7.673162 ]],

          [[10.008242 ]],

          [[ 6.870794 ]],

          [[15.625253 ]],

          [[ 6.0190406]],

          [[17.654442 ]],

          [[17.433084 ]],

          [[ 3.4854753]],

          [[ 3.10482  ]],

          [[ 2.8639004]]]]]], dtype=np.float32)

stdY = np.array([[[[[2.84856]]]]], dtype=np.float32)



def scale_data(data, axs, mean=None, std=None):
    ### Normalize the data for each lead time and variable 
    axs = tuple(axs)  # Convert axs to a tuple if it's a list
    if mean is None:
        mean = data.mean(axis=axs, keepdims=True)
    else:
        print('using precomputed mean')
    if std is None:
        std = data.std(axis=axs, keepdims=True)
    else:
        print('using precomputed std')
    data = data - mean  # zero mean
    data = data / std  # unit variance
    #data = data * 2 - 1
    return data, mean, std


class DiffScaleInterface(Dataset):
    """
    Interface / Abastract class containing all dataset-functionalities. Both DiffScale-Dataset variants inherit this
    for consistent input-behaviour
    """

    def _scale_inout(self, scale_fn=scale_data):
        #self.Y, self.prior = map(scale_fn, (self.Y, self.prior))
        self.Y, self.meanY, self.stdY = scale_fn(self.Y, axs=[0,1,2,3,4], mean=meanY, std=stdY)
        #self.prior, _, _ = scale_fn(self.prior, axs=[1,2])
        self.X, self.meanX, self.stdX = scale_fn(self.X, axs=[0,1,2,4,5], mean=meanX, std=stdX)
        # for lvl in range(self.X.shape[0]):
        #     self.X[lvl] = scale_fn(self.X[lvl])

    def _scale_prior(self, scale_fn=scale_data):
        self.prior, _, _ = scale_fn(self.prior, axs=[1,2])

    def _trafo_img(self, img):
        img = img.squeeze()
        img = F_trafo.resize(img[None,:], self.img_shape, interpolation=F_trafo.InterpolationMode.NEAREST)
        img = img.squeeze()
        return img

    def _trafo_conds(self, prior, lead_time, scale):
        return prior, lead_time/self.lead_time, scale/self.scale_max

    def _sample_level(self, n=1):
        return np.random.randint(low=0, high=self.lvls, size=n)

    def _sample_time_in(self, n=1):
        return np.random.randint(low=0, high=self.time_in, size=n)

    def _sample_lead_time(self, n=1):
        return np.random.randint(low=0, high=self.lead_time, size=n)

    def _get_time_Y(self, time_in, lead_time):
        return time_in + lead_time

    def _down_sample(self, img, scale_max, scale_min=1):
        assert scale_max >= scale_min, "impossible scale selection"
        scale = np.random.randint(low=scale_min, high=scale_max+1)
        new_shape = tuple(map(int, np.array(img.shape[-2:]) // scale))
        img = torch.stack([F_trafo.resize(i[None,:], new_shape, interpolation=F_trafo.InterpolationMode.BICUBIC)[0]
                        for i in img])
        return img, np.array([scale])

    def _pad(self, img, shape):
        _, H, W = img.shape
        padded = torch.zeros(shape)
        padded[:H, :W] = img
        return padded

    def __getitem__(self, idx):
        # select random scenario of level, time and lead time
        time_in = idx % self.time_in  #self._sample_time_in()
        lead_time = self._sample_lead_time()
        # gather input
        x = torch.from_numpy(self.X[time_in, lead_time]).squeeze().mean(dim=0)  #use the ensemble mean
        x = torch.stack([self._trafo_img(xi) for xi in x])
        # gather target
        y = torch.from_numpy(self.Y[time_in, lead_time])
        # downsample the input to the desired degree
        y, scale = self._down_sample(y, scale_max=self.scale_max)
        # gather conditioning inputs
        conds = list(map(lambda arr: torch.from_numpy(arr.astype(np.float32)), (self.prior, lead_time, scale)))
        # additional option: raw data only without weather priors
        if not self.weather_priors:
            x = x[-1][None,:]
        if not self.inputs:
            x = x[:-1]
        return self._trafo_img(y)[None,:], x, *self._trafo_conds(*conds)

    def __len__(self):
        return deepcopy(self.time_in) * self._duplicate_data


class DataDiffScale(DiffScaleInterface):
    """"""

    def __init__(self, root, fname='dict_s2s.pt', img_shape=[64, 64], scale_max=4, duplicate_data=100, train=True,
                 wheather_priors=True, inputs=True):
        """"""
        super().__init__()
        self._duplicate_data = duplicate_data
        self.weather_priors = wheather_priors
        self.inputs = inputs
        self.img_shape = img_shape
        dict_s2s = torch.load(path.join(root, fname))
        self.X = dict_s2s['LR_input'].detach().cpu().numpy()  # [2080, 46, 10, 10, 11, 11] 
        self.Y = dict_s2s['HR_target'].detach().cpu().numpy() # [2080, 46, 1, 64, 64]

        self.time_in, self.lead_time, self.embl_members, self.lvls, self.height, self.width = self.X.shape
        self._scale_inout() # here prior has not been defined, so we need to scale it separately

        if train:
            self.X = self.X[:int(0.85*self.time_in)]
            self.Y = self.Y[:int(0.85*self.time_in)]
        else:
            self.X = self.X[int(0.85*self.time_in):]
            self.Y = self.Y[int(0.85*self.time_in):]

        self.time_in, self.lead_time, self.embl_members, self.lvls, self.height, self.width = self.X.shape
        # to keep that order we need to transpose! or just change it X.shape -> [1768, 46, 10, 10, 11, 11] meaning: forecast_time (or time_in), lead_time, ensemble, variable, lat, lon
        # self.lvls, self.embl_members, self.time_in, self.lead_time, self.height, self.width = self.X.shape -> we need to be careful here 
        # new change 

        self.prior = self._trafo_img(dict_s2s['HR_topo']).detach().cpu().numpy() #[2, 64, 64]
        self.scale_max = scale_max
        self._scale_prior()
        #self._scale_inout()


class TestDataDiffScale(DiffScaleInterface):
    """"""

    def __init__(self, root, fname='dict_s2s_test.pt', img_shape=[64, 64], scale_max=4, duplicate_data=100, train=True,
                 wheather_priors=True, inputs=True):
        """"""
        super().__init__()
        print('NOTE: USING REAL-FORECASTS')
        self._duplicate_data = duplicate_data
        self.weather_priors = wheather_priors
        self.inputs = inputs
        self.img_shape = img_shape
        dict_s2s = torch.load(path.join(root, fname))
        self.X = dict_s2s['LR_input'].detach().cpu().numpy()  # [2080, 46, 10, 10, 11, 11] 
        self.Y = dict_s2s['HR_target'].detach().cpu().numpy() # [2080, 46, 1, 64, 64]

        self.time_in, self.lead_time, self.embl_members, self.lvls, self.height, self.width = self.X.shape
        self._scale_inout() # here prior has not been defined, so we need to scale it separately
        self.time_in, self.lead_time, self.embl_members, self.lvls, self.height, self.width = self.X.shape
        # to keep that order we need to transpose! or just change it X.shape -> [1768, 46, 10, 10, 11, 11] meaning: forecast_time (or time_in), lead_time, ensemble, variable, lat, lon
        # self.lvls, self.embl_members, self.time_in, self.lead_time, self.height, self.width = self.X.shape -> we need to be careful here 
        # new change 

        self.prior = self._trafo_img(dict_s2s['HR_topo']).detach().cpu().numpy() #[2, 64, 64]
        self.scale_max = scale_max
        self._scale_prior()
        #self._scale_inout()
