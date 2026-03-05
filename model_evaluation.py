r"""
Author: Maximilian Springenberg, Noelia Otero Felipe, Yuxin Xue & Jackie Ma
Affiliation: Fraunhofer HHI
License: This source code is licensed under the CC-by-NC license found in the
         LICENSE file in the root directory of this source tree.
"""
import torch
import matplotlib.pyplot as plt
import xarray as xr
import numpy as np
import pandas as pd
from eval import RMSELoss, crps_loss, MAE, ACC
from utils.utils_data import load_pkl, down_sample, create_xarray
from utils.utils_plots import plot_diffscale_area
import torch.nn.functional as F
from torchvision.transforms import functional as F_trafo
import argparse
import os


class Evaluation:
    
    def __init__(self, predictions, target, inputs_var, mean=None, std=None):
        """
        Evaluate model predictions using several metrics
        Params:
        -------
        predictions_dict (dict): dictionary with model predictions
        target (tensor): tensor with the target variable values
        inputs_var (tensor or list): tensor with the input-target values
        mean (tensor): climatological mean
        std (tensor): climatological spread
        """
        
        super(Evaluation, self).__init__()
         
        self.target = torch.tensor(target).squeeze() if not torch.is_tensor(target) else target
        self.inputs_var = torch.tensor(inputs_var) if not torch.is_tensor(inputs_var) else inputs_var
        predictions = torch.tensor(predictions) if not torch.is_tensor(predictions) else predictions
        mean = torch.tensor(mean) if not torch.is_tensor(mean) else mean
        std = torch.tensor(std) if not torch.is_tensor(std) else std
        self.lead_times = self.target.shape[1]
        self.forecast_times = self.target.shape[0]
        print("lead times used", self.lead_times)
    

        # Initialize metrics
        self.rmse = RMSELoss()
        self.mae = MAE()
        self.crps = crps_loss

        # Load climatology data
        if mean is not None and std is not None:
            print("loading clim")
            self.mean = mean
            self.std = std
        else:
            self.mean, self.std = self.get_climatology(self.target)
        
        metrics_dict = {}
       
        # Calculate ensemble mean and std for inputs
        self.inputs_var_ensmean = torch.tensor(np.nanmean(self.inputs_var, axis=2))
        self.inputs_var_ensstd = torch.tensor(np.nanstd(self.inputs_var, axis=2))
        
        # Calculate ensemble mean and std for predictions
        predictions_ensmean = torch.tensor(np.nanmean(predictions, axis=2))
        predictions_ensstd = torch.tensor(np.nanstd(predictions, axis=2))

        
        metrics_dict[f"BIAS"] = self.bias(self.target, predictions_ensmean)
        metrics_dict["BIAS_s2s"] = self.bias(self.target, self.inputs_var_ensmean)
        metrics_dict["BIAS_ref"] = self.bias(self.target, self.mean)

        metrics_dict[f"RMSE"] = self.metric_lead_times(self.rmse, self.target, predictions_ensmean, self.lead_times)
        metrics_dict[f"MAE"] = self.metric_lead_times(self.mae, self.target, predictions_ensmean, self.lead_times)
        metrics_dict[f"CRPS"] = self.metric_lead_times(self.crps, self.target, [predictions_ensmean, predictions_ensstd], self.lead_times)
        # Calculate metrics for S2S inputs
        metrics_dict["RMSE_s2s"] = self.metric_lead_times(self.rmse, self.target, self.inputs_var_ensmean, self.lead_times)
        metrics_dict["MAE_s2s"] = self.metric_lead_times(self.mae, self.target, self.inputs_var_ensmean, self.lead_times)
        metrics_dict["CRPS_s2s"] = self.metric_lead_times(self.crps, self.target, [self.inputs_var_ensmean, self.inputs_var_ensstd], self.lead_times)
        # Climatology-ref
        metrics_dict["RMSE_ref"] = self.metric_lead_times(self.rmse, self.target, self.mean, self.lead_times)
        metrics_dict["MAE_ref"] = self.metric_lead_times(self.mae, self.target, self.mean, self.lead_times)
        metrics_dict["CRPS_ref"] = self.metric_lead_times(self.crps, self.target, [self.mean, self.std], self.lead_times)
        # Add CRPSS 

        self.metrics_df = pd.DataFrame(metrics_dict, index=[f"Lead_{i+1}" for i in range(self.lead_times)])

        #  Add ACC
        self.acc_diffscale = ACC(predictions_ensmean, target, self.mean)
        self.acc_s2s = ACC(self.inputs_var_ensmean, target, self.mean)

        # Add spatial mae
        self.mae_diffscale = self.spatial_mae(self.target, predictions_ensmean)
        self.mae_s2s = self.spatial_mae(self.target, self.inputs_var_ensmean)

        # Add spatial crps
        self.crps_diffscale = self.metric_lead_times(self.crps, self.target, [predictions_ensmean, predictions_ensstd], self.lead_times, crps_spatial=True)
        self.crps_diffscale = self.crps_diffscale.view(self.forecast_times, self.lead_times,64,64)
        self.crps_s2s = self.metric_lead_times(self.crps, self.target, [self.inputs_var_ensmean, self.inputs_var_ensstd], self.lead_times, crps_spatial=True)
        self.crps_s2s = self.crps_s2s.view(self.forecast_times, self.lead_times,64,64)
        self.crps_ref = self.metric_lead_times(self.crps, self.target, [self.mean, self.std], self.lead_times, crps_spatial=True)
        self.crps_ref = self.crps_ref.view(self.forecast_times, self.lead_times,64,64)
        print("shape", self.crps_diffscale.shape)
        self.bias_diffscale = self.bias(self.target, predictions_ensmean, axs=None)
        self.bias_s2s = self.bias(self.target, self.inputs_var_ensmean, axs=None)

    def get_climatology(self, data):
        if isinstance(data, xr.Dataset):
            data = data.to_array().squeeze()
            data = data.transpose('forecast_time', 'lead_time', 'lat', 'lon')
            data_mn = data.mean(dim='forecast_time').squeeze()
            data_std = data.std(dim='forecast_time').squeeze()
            data_mn = torch.tensor(data_mn.values)
            data_std = torch.tensor(data_std.values)
        else:
            data_mn = torch.nanmean(data, axis=0)
            data_std = torch.std(data, axis=0)
            
        return data_mn, data_std

    @staticmethod
    def bias(true, pred, axs=(0,2,3)):
        bias = true - pred
        print("bias shape", bias.shape)
        if axs is not None:
            return torch.nanmean(bias, axis=axs)
        else:
            return bias
       
    # return  torch.nanmean(bias, axis=[0])

    def spatial_mae(self, true, pred, axs=None):
        mae = torch.abs(true - pred)
        if axs is not None:
            return torch.nanmean(mae, axis=axs)
        else:
            return mae
    
    def metric_lead_times(self, loss, target, predictions, lead_times, crps_spatial=False):
        lead_time_losses = []
        crps_time_lonlat = []
        for lead_time in range(lead_times):
            if isinstance(predictions, list):
                temp_loss = loss(predictions[0][:, lead_time, ...], predictions[1][:, lead_time,...], target[:, lead_time,...])
                lead_time_loss = temp_loss.mean()
              
            else:
                lead_time_loss = loss(target[:, lead_time,...], predictions[:, lead_time,...])

            if crps_spatial:
                crps_time_lonlat.append(temp_loss)
                lead_time_losses = torch.concat(crps_time_lonlat, axis=0)

            else:
                lead_time_losses.append(lead_time_loss.item())

        return torch.tensor(lead_time_losses)


        
    

def evaluate_all_scaling_factors(generated_samples, targets_lt, inputs_s, mean, std):
    """ Calculate the metrics for each scaling factors
        Params:
        -------
        generated_samples (tensor): generated samples [S, B, L, H, W] -> Scale_factor, Batch_Size (samples), Lead_time, H, W
        targets_lt (tensor): tensor with the target variable values
        inputs_s (tensor or list): tensor with the input-target values
        mean (tensor): climatological mean
        std (tensor): climatological spread
    """
    num_factors = len(generated_samples)
    evaluations = {}
    acc_diffscale = {}
    acc_s2s = {}
    mae_diffscale = {}
    mae_s2s = {}
    bias_diffscale = {}
    bias_s2s = {}
    crps_diffscale = {}
    crps_s2s = {}
    crps_ref = {}
    for factor in range(num_factors):
        predictions = generated_samples[factor]
        target = targets_lt[factor].squeeze()
        inputs_var = inputs_s[factor]
        mean_s = mean[factor]
        std_s = std[factor]

        evl = Evaluation(predictions, target, inputs_var, mean_s, std_s)
        evaluations[f"Factor_{factor}"] = evl.metrics_df
        acc_diffscale[f"Factor_{factor}"] = evl.acc_diffscale
        acc_s2s[f"Factor_{factor}"] = evl.acc_s2s
        mae_diffscale[f"Factor_{factor}"] = evl.mae_diffscale
        mae_s2s[f"Factor_{factor}"] = evl.mae_s2s
        bias_diffscale[f"Factor_{factor}"] = evl.bias_diffscale
        bias_s2s[f"Factor_{factor}"] = evl.bias_s2s
        crps_diffscale[f"Factor_{factor}"] = evl.crps_diffscale
        crps_s2s[f"Factor_{factor}"] = evl.crps_s2s
        crps_ref[f"Factor_{factor}"] = evl.crps_ref

    return evaluations, acc_diffscale, acc_s2s, mae_diffscale, mae_s2s, bias_diffscale, bias_s2s, crps_diffscale, crps_s2s, crps_ref


def plot_metrics(evaluations, plot_path):
    # Define the metrics you want to plot
    metrics = ['RMSE', 'MAE', 'CRPS', 'BIAS']
    lead_times = evaluations['Factor_0'].index

    # Create a subplot with one row per factor and one column per metric
    fig, axs = plt.subplots(len(evaluations), len(metrics), figsize=(15, 3 * len(evaluations)), sharex=True)

    for row, (factor, data) in enumerate(evaluations.items()):
        for col, metric in enumerate(metrics):
            ax = axs[row, col] if len(evaluations) > 1 else axs[col]
            ax.plot(lead_times, data[metric], marker='o',markersize=2, label='Diffscale')
            ax.plot(lead_times, data[f'{metric}_s2s'], marker='o',markersize=2, linestyle='--', label='S2S')
            ax.plot(lead_times, data[f'{metric}_ref'], marker='o',markersize=2, linestyle='--', color="black", label='Clim')
            
            ax.set_title(f'{metric}')
            if col == 0:
                ax.set_ylabel(f'{factor}')
            if row == len(evaluations) - 1:
                ax.set_xlabel('Lead Time')
            ax.grid(True)
            
            if row == 0 and col == len(metrics) - 1:
                ax.legend(loc='upper left', fontsize='small')

    plt.tight_layout()
    plt.savefig(os.path.join(plot_path, "evaluation_plot.png"))
    plt.close()  # Close the figure after saving to avoid display issues

    #plt.show()


def load_data(gen_path, clim_path):
    # Load generated data, scaling factors, lead times, targets, and inputs
    generated_samples = load_pkl(gen_path, 'generated_data')  # S,L,N,B,W,H
    scaling_factors = load_pkl(gen_path, 'scaling_factors')
    lead_times = load_pkl(gen_path, 'lead_times')
    targets = load_pkl(gen_path, 'targets')
    inputs = load_pkl(gen_path, 'inputs')
    # Transpose for consistent shape
    generated_samples = np.transpose(generated_samples, (0, 3, 1, 2, 4, 5))  # S,B,L,N,W,H
    targets = np.transpose(targets, (0, 3, 1, 2, 4, 5))
    inputs = np.transpose(inputs, (0, 3, 1, 2, 4, 5))


    # Load climatology statistics
    # We should load the normalized statistics
    mean_lt = torch.load(os.path.join(clim_path, "clim_norm_mean_lt.pt"))
    std_lt = torch.load(os.path.join(clim_path, "clim_norm_std_lt.pt"))

    return generated_samples, scaling_factors, lead_times, targets, inputs, mean_lt, std_lt

def preprocess_data(targets, inputs, scaling_factors):
    # Downsample targets if necessary
    if targets.shape[0] < 4:
        targets = torch.stack([down_sample(targets, s) for s in scaling_factors[:, 0]])
    
    # Upsample and downsample inputs if necessary
    if inputs.shape[0] < 4:
        print("Upsampling and downsampling inputs")
        inputs_64x64 = torch.stack([
            F_trafo.resize(i, (64, 64), interpolation=F_trafo.InterpolationMode.BILINEAR)
            for i in inputs[0]
        ])
        inputs_s = torch.stack([down_sample(inputs_64x64, s) for s in scaling_factors[:, 0]])
    else:
        inputs_s = inputs

    return targets, inputs_s


def denormalize_data(args, generated_samples, inputs_s, targets):
    if args.denormalize_data:
        mean_x = np.load(os.path.join(args.data_path, "statistics", "meanX.npy"))
        std_x = np.load(os.path.join(args.data_path, "statistics", "stdX.npy"))
        mean_y = np.load(os.path.join(args.data_path, "statistics", "meanY.npy"))
        std_y = np.load(os.path.join(args.data_path, "statistics", "stdY.npy"))

        # Apply denormalization logic 
        generated_samples_denormalized =  generated_samples * std_x.squeeze()[9] + mean_x.squeeze()[9] 
        inputs_s_denormalized =  inputs_s * std_x.squeeze()[9] + mean_x.squeeze()[9]
        targets_denormalized =  targets * std_y.squeeze() + mean_y.squeeze() 
         
    return generated_samples_denormalized, inputs_s_denormalized, targets_denormalized


def spatial_visualizations(args, generated_samples_denormalized, inputs_s_denormalized, target_denormalized ):
    # Convert to xarray for plotting
    # load coordinates
    lat_hr = np.load(os.path.join(args.data_path, "lat_hr.npy"))
    lon_hr = np.load(os.path.join(args.data_path, "lon_hr.npy"))
    preds_array = create_xarray(generated_samples_denormalized, lat_hr, lon_hr, 
                                dims=('scaling_factor', 'forecast_time', 'lead_time', 'ensemble', 'lat', 'lon'))

    inputs_s2s = create_xarray(inputs_s_denormalized, lat_hr, lon_hr, 
                                dims=('scaling_factor', 'forecast_time', 'lead_time', 'ensemble', 'lat', 'lon'))

    target_array = create_xarray(target_denormalized.squeeze(), lat_hr, lon_hr, 
                                dims=('scaling_factor', 'forecast_time', 'lead_time', 'lat', 'lon'))

    # Calculate ensemble means
    target_mean = target_array.mean(dim='forecast_time')
    inputs_mean_s2s = inputs_s2s.mean(dim='ensemble')
    inputs_mean = inputs_mean_s2s.mean(dim='forecast_time')
    preds_ens_mean = preds_array.mean(dim='ensemble')
    preds_mean = preds_ens_mean.mean(dim='forecast_time')
    lead_times = target_mean.shape[1]
    for s in range(0,4):
        s = int(s)
        plot_diffscale_area(target_mean, inputs_mean, preds_mean, s, args.path_output, lead_times)


def save_evaluations(evaluations, path_output, fname, plot=True):
    torch.save(evaluations, os.path.join(path_output, fname))
    if plot:
        plot_metrics(evaluations, path_output)
    


def parse_args():

    
    parser = argparse.ArgumentParser(description="Process data from configuration file.")
    parser.add_argument("--gen_path", type=str, default="/srv/data/noelia/exemplary_results/model.ckpt/", help="Path to the generated samples")
    parser.add_argument("--data_path", type=str, default="/srv/data/noelia/diffscale/dataset/", help="Path to the generated samples") 
    parser.add_argument("--clim_path", type=str, default="/srv/data/noelia/diffscale/dataset/climatology/6lt/", help="Path to the generated samples") 
    parser.add_argument("--save_plot", type=bool,  default= "True",  help="whether to save the plot or not")
    parser.add_argument("--denormalize_data", type=bool,  default= "True",  help="whether we want denormalize data")
    parser.add_argument("--path_output", type=str,  default= "/srv/data/noelia/diffscale_evaluation_211024/",  help="path to save the data")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    
    print("Loading data")
    # Load data
    generated_samples, scaling_factors, lead_times, targets, inputs, mean_lt, std_lt = load_data(
        args.gen_path, args.clim_path
    )
    print("processing data, if needed adding scaling factors")
    # Preprocess data
    _, inputs_s = preprocess_data(targets, inputs, scaling_factors)

    # Optional: Denormalize data
    generated_samples_denormalized, inputs_denormalized, targets_denormalized = denormalize_data(args, generated_samples, inputs_s, targets)
    # save denormalize values
    torch.save(generated_samples_denormalized, os.path.join(args.path_output, "generated_samples_denormalized.pt"))
    torch.save(inputs_denormalized, os.path.join(args.path_output, "inputs_denormalized.pt"))
    torch.save(targets_denormalized, os.path.join(args.path_output, "targets_denormalized.pt"))
    
    evaluations, acc_diffscale, acc_s2s, mae_diffscale, mae_s2s, bias_diffscale, bias_s2s, crps_diffscale, crps_s2s, crps_ref = evaluate_all_scaling_factors(generated_samples, targets, inputs_s, mean=mean_lt, std=std_lt)

    # Save evaluations and plot results
    save_evaluations(evaluations, args.path_output, "evaluation_metrics.pt")
    print("save spatial metrics")
    save_evaluations(acc_diffscale, args.path_output, "acc_diffscale.pt", plot=False)
    save_evaluations(acc_s2s, args.path_output, "acc_s2s.pt", plot=False)
    save_evaluations(mae_diffscale, args.path_output, "mae_diffscale.pt", plot=False)
    save_evaluations(mae_s2s, args.path_output, "mae_s2s.pt", plot=False)
    save_evaluations(bias_diffscale, args.path_output, "bias_diffscale.pt", plot=False)
    save_evaluations(bias_s2s, args.path_output, "bias_s2s.pt", plot=False)
    save_evaluations(crps_diffscale, args.path_output, "crps_diffscale.pt", plot=False)
    save_evaluations(crps_s2s, args.path_output, "crps_s2s.pt", plot=False)
    save_evaluations(crps_ref, args.path_output, "crps_ref.pt", plot=False)

    if args.save_plot:
        print("save spatial visualizations")
        spatial_visualizations(args, generated_samples_denormalized, inputs_denormalized, targets_denormalized)
