r"""
Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
import torch
import torch.nn as nn
import torch.utils.data
from typing import Union, Tuple, Callable
import numpy as np
import torch.nn.functional as F 
import argparse



def ACC(predictions, targets, climatology):
    """
    Compute the Anomaly Correlation Coefficient (ACC) given climatology.

    Args:
        predictions (torch.Tensor): Forecasted values
        targets (torch.Tensor): Observed values
        climatology (torch.Tensor): Climatological mean, shape 

    Returns:
        torch.Tensor: ACC values.
    """
    if not isinstance(predictions, torch.Tensor):
        predictions = torch.tensor(predictions)
    if not isinstance(targets, torch.Tensor):
        targets = torch.tensor(targets)
    if not isinstance(climatology, torch.Tensor):
        climatology = torch.tensor(climatology)

    # Compute anomalies
    anomalies_targets = targets - climatology
    anomalies_predictions = predictions - climatology
    valid_mask = ~torch.isnan(anomalies_targets) & ~torch.isnan(anomalies_predictions)

    # Replace NaNs with zero (values outside the valid_mask won't contribute to sums)
    anomalies_targets = torch.where(valid_mask, anomalies_targets, torch.tensor(0.0, device=predictions.device))
    anomalies_predictions = torch.where(valid_mask, anomalies_predictions, torch.tensor(0.0, device=predictions.device))

    numerator = torch.sum(anomalies_targets * anomalies_predictions, dim=0)  # Shape: (lead_time, H, W)

    # Compute ACC denominator (product of L2 norms across forecast_time)
    denominator = torch.sqrt(
        torch.sum(anomalies_targets**2, dim=0) * torch.sum(anomalies_predictions**2, dim=0)
    )  
    acc = numerator / (denominator + 1e-10)
    # mask again
    mask_nan = torch.isnan(torch.sum(targets, dim=0))  # Shape: (lead_time, H, W)
    acc = torch.where(~mask_nan, acc, torch.tensor(float('nan'), device=predictions.device))

    return acc


class RMSELoss(nn.Module):
    def __init__(self):
        super(RMSELoss, self).__init__()

    def forward(self, target, pred):
        # Filter out NaN values from target
        valid_indices = ~torch.isnan(target)
        pred = pred[valid_indices]
        target = target[valid_indices]
        
        # Compute RMSE
        mse = F.mse_loss(pred, target, reduction='mean')
        rmse = torch.sqrt(mse)
        return rmse


class MAE(nn.Module):
    """
    Compute mean absolute error (MAE)
    """

    def __init__(
        self,
    ):

        super(MAE, self).__init__()

    def forward(self,targets,  predictions):

        # Calculate the absolute differences between predictions and targets
        if predictions.shape != targets.shape:
            predictions = predictions.squeeze()

        abs_diff = torch.abs(predictions - targets)
        mask = ~torch.isnan(targets)
        # Calculate the mean absolute error
        mean_absolute_error = torch.nanmean(abs_diff[mask])

        return mean_absolute_error


def estimate_ens_mean_std(
            output_ensemble: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        output_mean = output_ensemble.mean(dim=1)
        output_std = output_ensemble.std(dim=1, unbiased=True)
        output_std = output_std.clamp(min=1e-6)
        return output_mean, output_std




_frac_sqrt_pi = 1 / np.sqrt(np.pi)
_normal_dist = torch.distributions.Normal(0., 1.)


def crps_loss(
        pred_mean: torch.Tensor,
        pred_stddev: torch.Tensor,
        target: torch.Tensor,
        eps: Union[int, float] = 1e-12
) -> torch.Tensor:
    normed_diff = (pred_mean - target + eps) / (pred_stddev + eps)
    try:
        cdf = _normal_dist.cdf(normed_diff)
        pdf = _normal_dist.log_prob(normed_diff).exp()
    except ValueError:
        print(normed_diff)
        raise ValueError
    crps = pred_stddev * (normed_diff * (2 * cdf - 1) + 2 * pdf - _frac_sqrt_pi)
    return crps


def crps_loss_v1(pred_mean,pred_stddev,target):
    # Split input
    mu = pred_mean
    sigma = pred_stddev

    # To stop sigma from becoming negative we first have to
    # convert it to the variance and then take the square root again.
    sigma = F.relu(sigma)

    # The following three variables are just for convenience
    loc = (target - mu) / torch.maximum(torch.tensor(1e-7), sigma)
    phi = 1.0 / torch.sqrt(2.0 * torch.tensor(torch.pi)) * torch.exp(-torch.square(loc) / 2.0)
    Phi = 0.5 * (1.0 + torch.erf(loc / torch.sqrt(torch.tensor(2.0))))

    # Compute the CRPS for each input/target pair
    crps = sigma * (loc * (2. * Phi - 1.) + 2 * phi - 1. / torch.sqrt(torch.tensor(torch.pi)))

    # Take the mean. The cost is now a scalar
    return crps.mean()


_default_lats = np.load("/srv/data/data_oterofelipe_springenberg/S2S/processed/latitudes.npy")


class WeightedScore(torch.nn.Module):
    """
    This weighted score wraps a given evaluation function to weight the score
    in latitudinal directions.
    The assumption is that the second last dimension represent the
    latitudinal dimension.

    Parameters
    ----------
    base_score : Callable
        This base score function evaluates a given prediction and target and
        output a non-rediced scored.
    lats : numpy.ndarray or None, optional (default = None)
        This array contains the latitudinal coordinates in degrees.
        If none the default latitudinal values for 32 grid points are used.
    """
    def __init__(
            self,
            base_score: Callable,
            lats: Union[np.ndarray, None] = None
    ):
        super().__init__()
        self._weights = None
        self.base_score = base_score
        self.weights = torch.nn.Parameter(
            self.estimate_weights(lats), requires_grad=False
        )

    @staticmethod
    def estimate_weights(lats: Union[np.ndarray, None]) -> torch.Tensor:
        """
        This method estimates the weights based on set latitudinal coordinates.
        After the first iteration, the weights are stored and simply returned if
        the type was not diff_meanchanged.

        Parameters
        ----------
        lats : numpy.ndarray
            This array contains the latitudinal coordinates in degrees.

        Returns
        -------
        weights : torch.Tensor
            The estimated weights.
        """
        if lats is None:
            lats = _default_lats
        weights = np.cos(np.deg2rad(lats))
        weights = weights / weights.mean()
        weights = torch.from_numpy(weights[:, None])
        return weights

    def forward(self, *args, **kwargs) -> torch.Tensor:
        non_reduced_score = self.base_score(*args, **kwargs)
        weighted_score = self.weights * non_reduced_score
        return weighted_score


def args_parser():
    ap = ArgumentParser()
    ap.add_argument('pth_preds')
    ap.add_argument('pth_targets')
    return ap


if __name__ == '__main__':
    args = args_parser().parse_args()
    with torch.no_grad():
        preds = torch.from_numpy(np.load(args.pth_preds))
        preds_mean = preds.mean(dim=1)
        preds_std = preds.std(dim=1)
        tgts = torch.from_numpy(np.load(args.pth_targets))
        print('CRPS: ', crps_loss(preds_mean, preds_std, tgts))
