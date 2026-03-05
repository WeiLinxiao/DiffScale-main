
# for plotting
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec


import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import datetime
import pandas as pd
import numpy as np
import os
from utils.utils_data import create_xarray
from matplotlib.colors import Normalize

import matplotlib.colors as mcolors
import torch


def plot_multiple_variables(da, lon, lat, n_rows, n_cols, idxtime=0):
    """
    Plot multiple variables in a grid.

    Args:
        da: xarray.DataArray with multiple variables.
        lon: Longitudes.
        lat: Latitudes.
        n_rows: Number of rows in the grid.
        n_cols: Number of columns in the grid.
    """
    num_variables = da.shape[0]
    
    # Create a grid layout
    fig, axes = plt.subplots(n_rows, n_cols, subplot_kw={'projection': ccrs.PlateCarree()}, 
                        figsize=(18, 12), gridspec_kw={'wspace': 0.1, 'hspace': 0.1})

    for i in range(n_rows):
        for j in range(n_cols):
            var_idx = i * n_cols + j
            if var_idx < num_variables:
                var_data = da[var_idx].isel(time=idxtime)
                im = axes[i, j].imshow(var_data, extent=(lon.min(), lon.max(), lat.min(), lat.max()), 
                                transform=ccrs.PlateCarree(), cmap='RdBu')
                axes[i, j].coastlines()
                axes[i, j].set_title(da.name)  # Use the DataArray name as the title

    # Add colorbar
    cbar_ax = fig.add_axes([0.95, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax)

    plt.show()
    
def plot_ensem(da, lon, lat, n_rows, n_cols, idxtime=0, idxstep=0):
    """
    Plot multiple variables in a grid.

    Args:
        da: xarray.DataArray with multiple variables.
        lon: Longitudes.
        lat: Latitudes.
        n_rows: Number of rows in the grid.
        n_cols: Number of columns in the grid.
    """
    n_members = da.shape[2]
    
    # Create a grid layout
    fig, axes = plt.subplots(n_rows, n_cols, subplot_kw={'projection': ccrs.PlateCarree()}, 
                        figsize=(18, 12), gridspec_kw={'wspace': 0.1, 'hspace': 0.1})

    for i in range(n_rows):
        for j in range(n_cols):
            var_idx = i * n_cols + j
            print(var_idx)
            if var_idx < n_members:
                var_data = da.isel(number=var_idx, step=idxstep, time=idxtime)
                im = axes[i, j].imshow(var_data, extent=(lon.min(), lon.max(), lat.min(), lat.max()), 
                                transform=ccrs.PlateCarree(), cmap='RdBu')
                axes[i, j].coastlines()
                axes[i, j].set_title(da.name)  # Use the DataArray name as the title

    # Add colorbar
    cbar_ax = fig.add_axes([0.95, 0.15, 0.02, 0.7])
    fig.colorbar(im, cax=cbar_ax)

    plt.show()
    
    
def compare_forecast_obs_valid_time(forecast, name_forecast, obs, name_obs, forecast_time, level=None):
    """Compare observations and forecast for one particular variable
    Parameters:
    forecast (xarray.Dataset)
    name_forecast (srt)
    obs (xarray.Dataset)
    name_obs (srt)
    valid_time (int)
    """
    
    lead_times = forecast.lead_time/pd.Timedelta(days=1)
    obs = obs[name_obs]
    forecast = forecast[name_forecast]
    
    
    if 'level' in obs.coords and level is not None:
        obs = obs.sel(level=level, forecast_time=forecast_time)
        obs_values = obs.mean(dim=['lat','lon']).compute()
        
    else:    
        obs_values = obs.sel(forecast_time=forecast_time).mean(dim=['lat','lon']).compute()
        
    if 'level' in forecast.coords and level is not None:
        forecast = forecast.sel(level=level, forecast_time=forecast_time)
        pred_values = forecast.isel(ensemble =0).mean(dim=['lat','lon']).compute()
    else:
        forecast = forecast.sel(forecast_time=forecast_time)
        pred_values = forecast.isel(ensemble =0).mean(dim=['lat','lon']).compute()
        
    time_toplot = pd.to_datetime(pred_values.forecast_time.values, "%Y-%m-%d").strftime('%Y-%m-%d')
    # Create a plot
    plt.plot(lead_times, obs_values, label='Observed')
    plt.plot(lead_times, pred_values, label='Predicted')

    # Add labels and legend
    plt.xlabel('lead time')
    plt.ylabel('Value')
    plt.title("forecast_time" + time_toplot)
    plt.legend()

    # Show the plot
    plt.show()
    
 
def plot_inputs_target(inputs, target, config_data, ensemble = 0, forecast_time=0, lead_time=0, ncols = 3):
    """
    Plot multiple variables in a grid.

    Args:
        inputs: xarray.DataArray 
        n_rows: Number of rows in the grid.
        n_cols: Number of columns in the grid.
    """
    n_figs = len(config_data['inputs_vars'])

    nrows = -(-n_figs // ncols)
    lon = inputs.lon.values
    lat = inputs.lat.values
    # Create a grid layout
    fig, axes = plt.subplots(figsize=(24, 3.3*nrows), ncols=ncols, nrows=nrows, subplot_kw={'projection': ccrs.PlateCarree()}, 
                        gridspec_kw={'wspace': 0.1, 'hspace': 0.1})
    
    if "ensemble" in  inputs.dims:
        inputs = inputs.isel(ensemble=ensemble)

    for i in range(n_figs):
        i_row = i // ncols
        i_col = i % ncols
        if forecast_time is None and lead_time is None:
            var_data = inputs[i,...]
        else:
            var_data = inputs[forecast_time, lead_time, i, ...]
        im = axes[i_row, i_col].imshow(var_data, extent=(lon.min(), lon.max(), lat.min(), lat.max()), 
                                       transform=ccrs.PlateCarree(), cmap='RdBu_r')
        axes[i_row, i_col].coastlines()
        axes[i_row, i_col].set_title(config_data['inputs_vars'][i])  # Use the DataArray name as the title
        cbar = fig.colorbar(im, ax=axes[i_row, i_col], extend='both')
        cbar.minorticks_on()
                
    # Plot target in the last subplot (only once)
    if forecast_time is None and lead_time is None:
         var_data = target.squeeze()
    else:
        var_data = target.squeeze()[forecast_time, lead_time, ...]
    im_target = axes[i_row, 1].imshow(var_data, extent=(var_data.lon.min(), var_data.lon.max(), var_data.lat.min(), var_data.lat.max()), 
                                       transform=ccrs.PlateCarree(), cmap='RdBu_r') # for a better comparison with S2S
    if i_row == 2:
        axes[i_row, 1].coastlines()
        axes[i_row, 1].set_title("Target")
        cbar = fig.colorbar(im_target, ax=axes[i_row, 1], extend='both')
        cbar.minorticks_on()
    else:
        # Hide extra axes
        axes[i_row, 1].axis('off')
    
plt.show()

def plot_inputs_target_from_tensor(inputs, target, lon, lat, ensemble=0, sample = 0, ncols=4):
    """
    Plot multiple variables in a grid.

    Args:
        inputs: torch.Tensor , [B, N, C, W, H]
        target: torch.Tensor , [B, N, C, W, H]
        config_data: dict
        ensemble: int, optional
        forecast_time: int, optional
        lead_time: int, optional
        ncols: int, optional
    """
    n_figs = inputs.shape[2]

    nrows = -(-n_figs // ncols)
    # Create a grid layout
    fig, axes = plt.subplots(figsize=(24, 3.3*nrows), ncols=ncols, nrows=nrows, subplot_kw={'projection': ccrs.PlateCarree()}, 
                        gridspec_kw={'wspace': 0.1, 'hspace': 0.1})
    
    if inputs.ndim == 5:  # Check if ensemble dimension exists
        inputs = inputs[0, ensemble, :, :, :]

    for i in range(n_figs):
        i_row = i // ncols
        i_col = i % ncols
       
        var_data = inputs[i]
        im = axes[i_row, i_col].imshow(var_data, extent=(lon.min(), lon.max(), lat.min(), lat.max()), 
                                       transform=ccrs.PlateCarree(), cmap='RdBu_r')
        axes[i_row, i_col].coastlines()
        cbar = fig.colorbar(im, ax=axes[i_row, i_col], extend='both')
        cbar.minorticks_on()
                
    
    target = target[0]
    var_data = target.squeeze()
    im_target = axes[i_row, 1].imshow(var_data, extent=(lon.min(), lon.max(), lat.min(), lat.max()), 
                                       transform=ccrs.PlateCarree(), cmap='RdBu_r') # for a better comparison with S2S
    print(i_row)
    if i_row == 2:
        axes[i_row, 1].coastlines()
        axes[i_row, 1].set_title("Target")
        cbar = fig.colorbar(im_target, ax=axes[i_row, 1], extend='both')
        cbar.minorticks_on()
    else:
        # Hide extra axes
        axes[i_row, 1].axis('off')
    
    plt.show()

def coordinates_correction(data1, data2):
    """This function correct the latitudes in the ERA5 to match with the S2S
       As a note: the values are the same, but for some reason when doing some calculations to combine the data 
       there is a mismatch in the coordinates"""
    unique_lat_data1 = np.unique(data1['lat'])
    unique_lat_data2 = np.unique(data2['lat'])

    # Check for inconsistent latitude values in norm_static
    inconsistent_latitudes = np.setdiff1d(unique_lat_data2, unique_lat_data1)
    if len(inconsistent_latitudes) > 0:
        # There are inconsistent latitudes, so we need to expand data.norm_static
        expanded_data = data2.interp(lat=unique_lat_data1)
    else:
        # No inconsistent latitudes, no need to expand data.norm_static
        expanded_data = data2
        
    return expanded_data

def compare_s2s_lead_times(data1, data2, forecast_time=0, ensemble=0):
    # Get the longitude and latitude values
    lon = data1.lon.values
    lat = data1.lat.values
    
    data2_exp = coordinates_correction(data1, data2)
    bias = data1-data2_exp
    # Count the number of lead times
    lead_times_count = len(data1['lead_time'])
    
    # Create subplots with coastlines
    fig, axes = plt.subplots(nrows=3, ncols=3, figsize=(20, 16), subplot_kw={'projection': ccrs.PlateCarree()},
                             gridspec_kw={'wspace': 0.2, 'hspace': 0.1})
    
    # Loop through subplots and plot lead times
    for i in range(lead_times_count):
        # Determine subplot position
        row = i // 3
        col = i % 3
        
        # Plot lead time from the first dataset
        var_data1 = data1.isel(lead_time=i, forecast_time=forecast_time, ensemble=ensemble)
        im = axes[0, col].imshow(var_data1, extent=(lon.min(), lon.max(), lat.min(), lat.max()), 
                               transform=ccrs.PlateCarree(), cmap='BrBG', vmin= 0, vmax=0.7)
        axes[0, col].coastlines()
        cbar = fig.colorbar(im, ax=axes[0, col], extend='both', fraction=0.046, pad=0.04)
        cbar.set_label('SM20 (S2S)', fontsize=12)
        cbar.minorticks_on()
        # Plot lead time from the second dataset
        var_data2 = data2.isel(lead_time=i, forecast_time=0)
        im2 = axes[1, col].imshow(var_data2, extent=(lon.min(), lon.max(), lat.min(), lat.max()), 
                               transform=ccrs.PlateCarree(), cmap='BrBG', vmin= 0, vmax=0.7)
        cbar = fig.colorbar(im2, ax=axes[1, col], extend='both', fraction=0.046, pad=0.04)
        cbar.set_label('SM20 (ERA5)', fontsize=12)
        # Add coastlines
        axes[1, col].coastlines()
        
        var_bias = bias.isel(lead_time=i, forecast_time=0, ensemble=ensemble)
        im3 = axes[2, col].imshow(var_bias, extent=(lon.min(), lon.max(), lat.min(), lat.max()), 
                               transform=ccrs.PlateCarree(), cmap='RdBu_r')
        cbar = fig.colorbar(im3, ax=axes[2, col], extend='both', fraction=0.046, pad=0.04)
        cbar.set_label('BIAS', fontsize=12)
        # Add coastlines
        axes[2, col].coastlines()
        
        # Set title for the subplot
        axes[row, col].set_title(f'Lead Time (weeks) {i+1}', fontsize=15)
    
    # Adjust layout and display the plot
    plt.tight_layout()
    plt.show()
    
    

def compare_xarray(s2s_data, era5, forecast_time, lead_times = [0,1]):
    num_rows = 2  # Two rows: one for low-res, one for high-res
    num_cols = len(lead_times)
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(4*num_cols, 6*num_rows), subplot_kw={'projection': ccrs.PlateCarree()})

    for i, lead_time in enumerate(lead_times):
        # Plot low resolution data
        low_res = s2s_data.sel(variable=9, forecast_time=forecast_time, lead_time=lead_time)
        low_res.plot(ax=axes[0, i], transform=ccrs.PlateCarree(), cmap='RdBu_r', extend='both')
        axes[0, i].coastlines()
        axes[0, i].add_feature(cfeature.BORDERS)
        axes[0, i].gridlines(draw_labels=True)
        axes[0, i].set_title(f"Lead Time {lead_time}")

        # Plot high resolution data
        high_res = era5.sel(forecast_time=forecast_time, lead_time=lead_time)
        high_res.plot(ax=axes[1, i], transform=ccrs.PlateCarree(), cmap='RdBu_r', extend='both')
        axes[1, i].coastlines()
        axes[1, i].add_feature(cfeature.BORDERS)
        axes[1, i].gridlines(draw_labels=True)

    fig.text(0.5, 0.95, 'Ensmean S2S (LR)', ha='center', fontsize=16)
    fig.text(0.5, 0.47, 'ERA5 (HR)', ha='center', fontsize=16)
    plt.tight_layout()
    plt.show()




def plot_diffscale_area(target_array, inputs_mean_s2s, preds_ens_mean, s, out_path, lead_times):


    num_rows = 3  # Two rows: one for low-res, one for high-res
    num_cols = lead_times
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(4*num_cols, 4*num_rows), subplot_kw={'projection': ccrs.PlateCarree()},layout='constrained')
    # preds_maskneg_ens_mean = preds_ens_mean.where(target_array >= 0, np.nan)
    vmin = min(target_array.min().values, preds_ens_mean.min().values, inputs_mean_s2s.min().values)
    vmax = max(target_array.max().values, preds_ens_mean.max().values, inputs_mean_s2s.max().values)
    print(vmin)
    print(vmax)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    print(norm)
    for i in range(0, lead_times): 
        target = target_array.sel(scaling_factor = s, lead_time=i)
        im = target.plot(ax=axes[0, i], cmap='BrBG', transform=ccrs.PlateCarree(), add_colorbar=False, norm=norm)
        axes[0, i].coastlines()
        axes[0, i].add_feature(cfeature.BORDERS)
        axes[0, i].gridlines(draw_labels=True)
        axes[0, i].set_title(f"Lead Time {i+1}")

    cb = fig.colorbar(im, ax=axes[0, :], orientation='horizontal', shrink=0.8)
    cb.set_label('Target')


    for i in range(0, lead_times): 
        pred = preds_ens_mean.sel(scaling_factor = s, lead_time=i)
        im = pred.plot(ax=axes[1, i], cmap='BrBG', transform=ccrs.PlateCarree(), add_colorbar=False, norm=norm)
        axes[1, i].coastlines()
        axes[1, i].add_feature(cfeature.BORDERS)
        axes[1, i].gridlines(draw_labels=True)
        axes[1, i].set_title(f"Lead Time {i+1}")

    cb = fig.colorbar(im, ax=axes[1, :], orientation='horizontal', shrink=0.8)
    cb.set_label('Diffscale')



    for i in range(0, lead_times):  # Assuming 7 lead times
        # Plot low resolution data
       # low_res = inputs_mean_s2s.sel(scaling_factor = s,lead_time=i)
        low_res = inputs_mean_s2s.sel(scaling_factor = s,lead_time=i)
        im = low_res.plot(ax=axes[2, i], transform=ccrs.PlateCarree(), cmap='BrBG', add_colorbar=False, norm=norm)
        axes[2, i].coastlines()
        axes[2, i].add_feature(cfeature.BORDERS)
        axes[2, i].gridlines(draw_labels=True)
        axes[2, i].set_title(f"Lead Time {i+1}")

    cb = fig.colorbar(im, ax=axes[2, :], orientation='horizontal', shrink=0.8)
    cb.set_label(f'Input S2S {0}')

    plt.suptitle(f'Scaling Factor: {s}', fontsize=16)

    if out_path is None:
         plt.show()
    else:
        plt.savefig(os.path.join(out_path, f'Factor_{s}_spatial_plot.png'))
        plt.close()




def plot_metrics_v2(evaluations, plot_path, steps, clim=False):
    """Plot deterministic and probabilistic metrics in separate figures, with one global legend per figure."""
    
    # Define the metrics to plot
    metrics_d = ['RMSE', 'MAE', 'BIAS']  # Example deterministic metrics
    metrics_p = ['CRPS', 'CRPSS']  # Example probabilistic metrics
    factor_title = ['Factor S', 'Factor S/2', 'Factor S/3', 'Factor S/4']
    # Determine the number of factors in the evaluations dictionary
    num_factors = len(evaluations)

    # Create figure for deterministic metrics (metrics_d)
    fig_d, axs_d = plt.subplots(len(metrics_d), num_factors, figsize=(5 * num_factors, 4 * len(metrics_d)), sharex=True)
    
    # Create figure for probabilistic metrics (metrics_p)
    fig_p, axs_p = plt.subplots(len(metrics_p), num_factors, figsize=(5 * num_factors, 4 * len(metrics_p)), sharex=True)

    # Ensure axs_d and axs_p are always 2D arrays (even if there is only one factor or one metric)
    if num_factors == 1:
        axs_d = axs_d.reshape(len(metrics_d), 1)
        axs_p = axs_p.reshape(len(metrics_p), 1)
    elif len(metrics_d) == 1:
        axs_d = axs_d.reshape(1, num_factors)
    elif len(metrics_p) == 1:
        axs_p = axs_p.reshape(1, num_factors)

    # Loop through each factor
    for col, (factor, data_list) in enumerate(evaluations.items()):
   
        # Initialize lists to store legend handles and labels for deterministic and probabilistic metrics
        handles_d, labels_d = [], []
        handles_p, labels_p = [], []

        # Plot deterministic metrics (metrics_d) for each factor
        for row, metric in enumerate(metrics_d):
            s2s_plotted = False  # Ensure S2S is plotted only once per metric
            
            # Plot S2S line for deterministic metrics
            if f'{metric}_s2s' in data_list[0].columns:
                lead_times = data_list[0].index  # Use lead times from the first step (assumed consistent across steps)
                line, = axs_d[row, col].plot(lead_times, data_list[0][f'{metric}_s2s'], marker='o', markersize=2, linestyle='--', label='S2S-ECMWF')
                if 'S2S-ECMWF' not in labels_d:  # Check to avoid duplicate legend entries
                    handles_d.append(line)
                    labels_d.append('S2S-ECMWF')
                s2s_plotted = True  # Mark S2S as plotted
            
            # Plot the main metric for deterministic metrics
            for step, data in zip(steps, data_list):
                lead_times = data.index  # Assuming data is a DataFrame with lead times as the index
                line, = axs_d[row, col].plot(lead_times, data[metric], marker='o', markersize=2, label=f'Step {step}')
                if f'Step {step}' not in labels_d:  # Check to avoid duplicate legend entries
                    handles_d.append(line)
                    labels_d.append(f'Step {step}')
            
            # Set titles and labels for deterministic metrics
            axs_d[row, col].set_title(f'{factor_title[col]}')
            if row == len(metrics_d) - 1:  # Set the x-label for the last row
                axs_d[row, col].set_xlabel('Lead Time')
            axs_d[row, col].set_ylabel(metric)
            axs_d[row, col].grid(True)
        
        # Plot probabilistic metrics (metrics_p) for each factor
        for row, metric in enumerate(metrics_p):
            s2s_plotted = False  # Ensure S2S is plotted only once per metric
            
            # Plot S2S line for probabilistic metrics
            if f'{metric}_s2s' in data_list[0].columns:
                lead_times = data_list[0].index  # Use lead times from the first step (assumed consistent across steps)
                line, = axs_p[row, col].plot(lead_times, data_list[0][f'{metric}_s2s'], marker='o', markersize=2, linestyle='--', label='S2S-ECMWF')
                if 'S2S-ECMWF' not in labels_p:  # Check to avoid duplicate legend entries
                    handles_p.append(line)
                    labels_p.append('S2S-ECMWF')
                s2s_plotted = True  # Mark S2S as plotted
            
            # Plot the main metric for probabilistic metrics
            for step, data in zip(steps, data_list):
                lead_times = data.index  # Assuming data is a DataFrame with lead times as the index
                line, = axs_p[row, col].plot(lead_times, data[metric], marker='o', markersize=2, label=f'Step {step}')
                if f'Step {step}' not in labels_p:  # Check to avoid duplicate legend entries
                    handles_p.append(line)
                    labels_p.append(f'Step {step}')
            
            # Set titles and labels for probabilistic metrics
            axs_p[row, col].set_title(f'{factor_title[col]}')
            if row == len(metrics_p) - 1:  # Set the x-label for the last row
                axs_p[row, col].set_xlabel('Lead Time')
            axs_p[row, col].set_ylabel(metric)
            axs_p[row, col].grid(True)

        # Add global legends to each figure (deterministic and probabilistic)
        fig_d.legend(handles=handles_d, labels=labels_d, loc='upper center', ncol=3, fontsize='small')
        fig_p.legend(handles=handles_p, labels=labels_p, loc='upper center', ncol=3, fontsize='small')

    # Adjust layout and save or show plots
    fig_d.tight_layout()
    fig_p.tight_layout()

    # Save the plot
    # plt.savefig(plot_path)  # Save the plot at the specified path
    plt.show()  # Show the plot
    # plt.close()  # Optionally close the plot to free up memory


def convert_dict_to_tensor(data_dict):
    acc_tensor = torch.zeros(4, 6, 64, 64)
    for scale_factor, acc_values in data_dict.items():
        scale_factor = int(scale_factor.split('_')[1])
        acc_tensor[scale_factor, :, :, :] = acc_values

    return(acc_tensor)

def convert_mae_to_tensor(data_dict):
    data_tensor = torch.zeros(4, 104, 6, 64, 64)
    for scale_factor, values in data_dict.items():
        scale_factor = int(scale_factor.split('_')[1])

        data_tensor[scale_factor, :, :, :, :] = values

    return(data_tensor)

def plot_spatial_metric(metric_diffscale, metric_s2s, coords_path, scaling_factor, forecast_time = None, cbar_name = 'S', metric = "ACC", cmap= "RdBu_r",  save_path = None):

    lat_hr = np.load(os.path.join(coords_path, "lat_hr.npy"))
    lon_hr = np.load(os.path.join(coords_path, "lon_hr.npy"))
    
   
   
    if forecast_time is not None:
        print(metric_diffscale.shape)
        metric_diffscale_array = create_xarray(metric_diffscale, lat_hr, lon_hr, 
                    dims=('scaling_factor', 'forecast_time', 'lead_time', 'lat', 'lon'))

        metric_s2s_array = create_xarray(metric_s2s, lat_hr, lon_hr, 
                        dims=('scaling_factor', 'forecast_time', 'lead_time', 'lat', 'lon'))

        metric_diffscale_array = metric_diffscale_array.mean(dim='forecast_time')
        metric_s2s_array = metric_s2s_array.mean(dim='forecast_time')
    
    else:
        metric_diffscale_array = create_xarray(metric_diffscale, lat_hr, lon_hr, 
                        dims=('scaling_factor', 'lead_time', 'lat', 'lon'))

        metric_s2s_array = create_xarray(metric_s2s, lat_hr, lon_hr, 
                        dims=('scaling_factor', 'lead_time', 'lat', 'lon'))

    if metric =="ACC":
        min_val = min(np.nanmin(metric_s2s_array), np.nanmin(metric_diffscale_array))
        max_val = 1
    else:
        min_val = min(np.nanmin(metric_s2s_array), np.nanmin(metric_diffscale_array))
        max_val = max(np.nanmax(metric_s2s_array), np.nanmax(metric_diffscale_array))
        print(min_val)
        print(max_val)
    if metric =="MAE":
        cmap= 'bwr'
        if min_val >= 0 or max_val <= 0:
            # Fall back to Normalize instead of TwoSlopeNorm
            norm = Normalize(vmin=min_val, vmax=max_val)
        else:
            norm = mcolors.TwoSlopeNorm(vmin=min_val, vcenter=0, vmax=max_val)

    else:
        norm = Normalize(vmin=min_val, vmax=max_val)


    lead_times = 6
    num_rows = 2  # Two rows: one for low-res, one for high-res
    num_cols = lead_times
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(4*num_cols, 4*num_rows), subplot_kw={'projection': ccrs.PlateCarree()},layout='constrained')
    


    for i in range(0, lead_times):  # Assuming 7 lead times
            # Plot low resolution data
        # low_res = inputs_mean_s2s.sel(scaling_factor = s,lead_time=i)
            low_res = metric_s2s_array.sel(scaling_factor = scaling_factor,lead_time=i)
            im = low_res.plot(ax=axes[0, i], transform=ccrs.PlateCarree(), cmap=cmap, norm=norm, add_colorbar=False)
            axes[0, i].coastlines()
            axes[0, i].add_feature(cfeature.BORDERS)
            # axes[1, i].gridlines(draw_labels=False)
            axes[0, i].set_title(f"Lead Time {i+1}")

    # cb = fig.colorbar(im, ax=axes[0, :], orientation='horizontal', shrink=0.8)
    # cb.set_label(f'Input S2S {0}')
    axes[0, 0].annotate("S2S-ECMWF", xy=(-0.1, 0.5), xycoords='axes fraction', 
                        va='center', ha='center', rotation=90, fontsize=12)


    for i in range(0, lead_times): 
        diffscale = metric_diffscale_array.sel(scaling_factor = scaling_factor, lead_time=i)
        im = diffscale.plot(ax=axes[1, i], cmap=cmap, transform=ccrs.PlateCarree(),norm=norm, add_colorbar=False)
        axes[1, i].coastlines()
        axes[1, i].add_feature(cfeature.BORDERS)
        # axes[0, i].gridlines(draw_labels=True)
        axes[1, i].set_title(f"Lead Time {i+1}")

    cb = fig.colorbar(im, ax=axes[1, :], orientation='horizontal', shrink=5.5, extend = 'both')
    cb.set_label(f"{metric}")
    axes[1, 0].annotate("Diffscale", xy=(-0.1, 0.5), xycoords='axes fraction', 
                        va='center', ha='center', rotation=90, fontsize=12)

    # common title
    fig.suptitle(f"Factor {cbar_name}", fontsize=16, y=1.05)

    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Plot saved to {save_path}")
    
    # Show the plot
    plt.show()





def plot_spatial_metric_all_factors(metric_diffscale, metric_s2s, coords_path, forecast_time=None, 
                                    factors=['S', 'S/2', 'S/3', 'S/4'], metric="ACC", 
                                    cmap="RdBu_r", save_path=None):

    # Load coordinates
    lat_hr = np.load(os.path.join(coords_path, "lat_hr.npy"))
    lon_hr = np.load(os.path.join(coords_path, "lon_hr.npy"))
    
    # Create xarray objects for metrics
    dims = ('scaling_factor', 'forecast_time', 'lead_time', 'lat', 'lon') if forecast_time else ('scaling_factor', 'lead_time', 'lat', 'lon')
    metric_diffscale_array = create_xarray(metric_diffscale, lat_hr, lon_hr, dims=dims)
    metric_s2s_array = create_xarray(metric_s2s, lat_hr, lon_hr, dims=dims)

    if forecast_time:
        metric_diffscale_array = metric_diffscale_array.mean(dim='forecast_time')
        metric_s2s_array = metric_s2s_array.mean(dim='forecast_time')

    # Determine normalization for color scale
    if metric == "ACC":
        # min_val = -1 
        min_val = min(np.nanmin(metric_s2s_array), np.nanmin(metric_diffscale_array))
        max_val = 1
    else:
        min_val = min(np.nanmin(metric_s2s_array), np.nanmin(metric_diffscale_array))
        max_val = max(np.nanmax(metric_s2s_array), np.nanmax(metric_diffscale_array))
    
    if metric == 'BIAS':
        cmap = 'bwr'
        norm = mcolors.TwoSlopeNorm(vmin=min_val, vcenter=0, vmax=max_val) 
    else:
        norm = Normalize(vmin=min_val, vmax=max_val)

    if metric == "MAE":
        cmap = 'YlGnBu'
        norm = Normalize(vmin=0, vmax=max_val)

    # Prepare the figure
    num_factors = len(factors)
    lead_times = metric_s2s_array.sizes['lead_time']
    num_rows = num_factors * 2  # Two rows per factor: ECMWF and Diffscale
    num_cols = lead_times

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(3.5 * num_cols, 4 * num_rows), 
                             subplot_kw={'projection': ccrs.PlateCarree()}, layout='constrained')

    for f_idx, factor in enumerate(factors):
        for lead_time in range(lead_times):
            # ECMWF plot (top row for the factor)
            ax = axes[f_idx * 2, lead_time]
            low_res = metric_s2s_array.sel(scaling_factor=f_idx, lead_time=lead_time)
            im = low_res.plot(ax=ax, transform=ccrs.PlateCarree(), cmap=cmap, norm=norm, add_colorbar=False)
            ax.coastlines()
            ax.add_feature(cfeature.BORDERS)
            if f_idx == 0:  # Add title only for the first row
                ax.set_title(f"Bin {lead_time + 1}", fontsize=18)
            
            ax.tick_params(axis='both', which='major', labelsize=16)
            if lead_time == 0:
                ax.annotate(f"ECMWF ({factor})", xy=(-0.1, 0.5), xycoords='axes fraction', 
                            va='center', ha='center', rotation=90, fontsize=18)

            # Diffscale plot (bottom row for the factor)
            ax = axes[f_idx * 2 + 1, lead_time]
            diff_res = metric_diffscale_array.sel(scaling_factor=f_idx, lead_time=lead_time)
            im = diff_res.plot(ax=ax, transform=ccrs.PlateCarree(), cmap=cmap, norm=norm, add_colorbar=False)
            ax.coastlines()
            ax.add_feature(cfeature.BORDERS)
            ax.tick_params(axis='both', which='major', labelsize=16) 
            if lead_time == 0:
                ax.annotate(f"Diffscale ({factor})", xy=(-0.1, 0.5), xycoords='axes fraction', 
                            va='center', ha='center', rotation=90, fontsize=18)

    # Add a colorbar
    cbar = fig.colorbar(im, ax=axes, orientation='horizontal', shrink=0.9, pad=0.02, extend='both',aspect=40)
    cbar.set_label(f"{metric}", fontsize=16)  # Larger label font size
    cbar.ax.tick_params(labelsize=14)        # Larger tick labels


    # Add a common title
    # fig.suptitle("Spatial Metric Comparison Across Scaling Factors", fontsize=16, y=1.02)

    # Save or show the plot
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Plot saved to {save_path}")
    plt.show()




def plot_figpaper_metrics(output_paths, metrics, factor_labels, labels_exp, colors_exp):
    """
    Plot evaluation metrics from experiment results.

    Parameters:
    - output_paths: List of paths to the experiment directories containing `evaluation_metrics.pt`.
    - metrics: List of metrics to plot (e.g., ['MAE', 'CRPSS']).
    - factor_labels: List of factor labels (e.g., ['S', 'S/2', 'S/3', 'S/4']).
    - labels_exp: List of experiment labels corresponding to `output_paths`.
    - colors_exp: List of colors for each experiment.

    Returns:
    - None
    """
    # Set global font size
    plt.rcParams.update({
        'font.size': 18,
        'axes.titlesize': 18,
        'axes.labelsize': 18,
        'legend.fontsize': 18,
        'xtick.labelsize': 18,
        'ytick.labelsize': 18
    })

    # Prepare subplots
    num_metrics = len(metrics)
    num_factors = len(factor_labels)
    fig, axs = plt.subplots(num_metrics, num_factors, figsize=(5 * num_factors, 4 * num_metrics), sharex=True)

    # Ensure axs is a 2D array
    if num_metrics == 1:
        axs = axs.reshape((num_metrics, num_factors))

    # Collect labels and handles for a single legend
    all_handles = []
    all_labels = []

    # Function to load metrics from .pt files
    def load_metrics(metrics_file):
        return torch.load(metrics_file)

    # Process each experiment
    for i, out in enumerate(output_paths):
        print(f"Processing experiment {i + 1}: {out}")

        # Load the metrics file
        metrics_file = os.path.join(out, 'evaluation_metrics.pt')
        try:
            metrics_data = load_metrics(metrics_file)
        except FileNotFoundError as e:
            print(e)
            continue

        # Iterate through each factor and metric
        for col, factor in enumerate(factor_labels):
            factor_data = metrics_data.get(f'Factor_{col}', None)
            if factor_data is None:
                print(f"No data found for {factor}")
                continue

            for row, metric in enumerate(metrics):
                if metric == 'CRPSS':
                    crps_data = factor_data.get('CRPS', None)
                    crps_ref_data = factor_data.get('CRPS_ref', None)

                    if crps_data is None or crps_ref_data is None:
                        print(f"Missing CRPS or CRPS_ref for {factor}, skipping CRPSS.")
                        continue

                    # Compute CRPSS
                    values = 1 - (crps_data.values / crps_ref_data.values)
                else:
                    metric_data = factor_data.get(metric, None)
                    if metric_data is None:
                        print(f"No data for {metric} in {factor}")
                        continue
                    values = metric_data.values

                leads = range(len(values))
                bin_labels = [f'Bin{i + 1}' for i in range(len(values))]

                # Plot data
                line, = axs[row, col].plot(leads, values, label=labels_exp[i], linewidth=2, color=colors_exp[i])
                axs[row, col].set_xticks(range(len(values)))
                axs[row, col].set_xticklabels(bin_labels)

                # Collect handles for legend
                if line.get_label() not in all_labels:
                    all_handles.append(line)
                    all_labels.append(line.get_label())

            # Plot S2S and reference lines (first experiment only)
            if i == 0:
                for row, metric in enumerate(metrics):
                    if metric == 'CRPSS':
                        s2s_values = factor_data.get(f'CRPS_s2s', None)
                        ref_values = factor_data.get(f'CRPS_ref', None)

                        if s2s_values is not None and ref_values is not None:
                            crpss_s2s_values = 1 - (s2s_values.values / ref_values.values)
                            line, = axs[row, col].plot(
                                leads, crpss_s2s_values,
                                label="ECMWF",
                                color='green', linestyle='-.', linewidth=2
                            )
                            if line.get_label() not in all_labels:
                                all_handles.append(line)
                                all_labels.append(line.get_label())

                    s2s_values = factor_data.get(f'{metric}_s2s', None)
                    ref_values = factor_data.get(f'{metric}_ref', None)

                    if ref_values is not None:
                        line, = axs[row, col].plot(
                            leads, ref_values.values, label="Climatology",
                            linestyle='--', color='black', linewidth=2
                        )
                        if line.get_label() not in all_labels:
                            all_handles.append(line)
                            all_labels.append(line.get_label())

                    if s2s_values is not None:
                        line, = axs[row, col].plot(
                            leads, s2s_values.values, label="ECMWF",
                            color='green',linestyle='-.', linewidth=2
                        )
                        if line.get_label() not in all_labels:
                            all_handles.append(line)
                            all_labels.append(line.get_label())

    # Customize each subplot
    for row, metric in enumerate(metrics):
        for col, factor in enumerate(factor_labels):
            axs[row, col].set_title(f"{metric} - {factor}")
            axs[row, col].set_ylabel(metric)

    # Add a single legend for the entire figure
    ordered_labels = ["Climatology", "ECMWF"] + labels_exp
    ordered_handles = [all_handles[all_labels.index(label)] for label in ordered_labels if label in all_labels]
    fig.legend(ordered_handles, ordered_labels, loc='upper center', ncol=len(ordered_labels), bbox_to_anchor=(0.5, 1.05))

    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the legend

    # Show the plot
    plt.show()

