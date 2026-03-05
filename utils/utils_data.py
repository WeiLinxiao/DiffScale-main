import numpy as np
import xarray as xr
import pandas as pd
import os
import pickle
from datetime import datetime, timedelta
from torchvision.transforms import functional as F_trafo
import torch
import numpy as np

def rename_dimensions_variables(ds):
    """Rename dimensions and attributes of the given dataset to homogenize data."""
    if 'latitude' in ds.dims:
        ds = ds.rename({'latitude': 'lat'})
    if 'longitude' in ds.dims:
        ds = ds.rename({'longitude': 'lon'})
    if 'isobaricInhPa' in ds.dims:
        ds = ds.rename({'isobaricInhPa': 'level'})
 
    return ds

def rename_forecasts(ds):
    """For the forecast data rename other dimensions for consistency in the analysis: ensemble, lead_time, forecast_time."""
    if 'number' in ds.dims:
        ds = ds.rename({'number': 'ensemble'})
    if 'step' in ds.dims:
        ds = ds.rename({'step': 'lead_time'})
    if 'time' in ds.dims:
        ds = ds.rename({'time': 'forecast_time'})        

    return ds


def temporal_slice(ds, start, end):
    """Slice along the temporal dimension."""
    ds = ds.sel(time=slice(start, end))

    try:
        # Attempt to drop 'time_bnds' variable if present
        ds = ds.drop_vars('time_bnds')
    except ValueError:
        # 'time_bnds' variable not present, no need to drop it
        pass

    return ds


def convert_regular_longitude(lon):
    """Convert the longitudes from 0-360 to -180-180"""
    
    if lon > 180:
        return lon - 360
    else:
        return lon

def rev_lat(data):
    """reverse the latitude indices"""

    if data.lat[0].values < data.lat[1].values:
        data = data.reindex(lat=list(reversed(data.lat)))
    return data

def convert_xarray_lon(ds):
    
    return ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180)).sortby('lon')
    
def spatial_slice(ds, lon_bnds, lat_bnds):
    """Slice along the spatial dimension."""
    
    if lon_bnds != None:
        if ds.lon[0].values < ds.lon[1].values:
            ds = ds.sel(lon=slice(min(lon_bnds), max(lon_bnds)))
        else:
            ds = ds.sel(lon=slice(max(lon_bnds), min(lon_bnds)))
            
    if lat_bnds != None:
        if ds.lat[0].values < ds.lat[1].values:
            ds = ds.sel(lat=slice(min(lat_bnds), max(lat_bnds)))
        else:
            ds = ds.sel(lat=slice(max(lat_bnds), min(lat_bnds)))

    return ds


def read_file(root_file):
        """
        Function to read NetCDF file

        Parameters:
        - root_file (str): NetCDF files.

        Returns:
        - xr.Dataset: The NetCDF dataset.
        """
        return xr.open_dataset(root_file)

def read_mfiles(root_path):
        """
        Function to read NetCDF files from a directory.

        Parameters:
        - root_path (str): path to the NetCDF files.

        Returns:
        - xr.Dataset: The NetCDF dataset.
        """
        return xr.open_mfdataset(root_path)

def read_ncvar(file):
        """
        Function to read NetCDF files from a directory.

        Parameters:
        - file (str): NetCDF file with single var.

        Returns:
        - xr.Dataset: The NetCDF dataset.
        """
        return xr.open_dataarray(file)
    

def get_initialization_dates(year):
    """
        Extract the initialization dates from the forecast
        Parameters:
        - year (int)

        Returns:
        - dates of initialization (datetime)
    """
    # Get the first day of the year
    start_date = datetime(year, 1, 1)
    Mon_difference = (start_date.weekday() - 0) % 7  # 0 represents Monday
    Thurs_difference = (start_date.weekday() - 3) % 7  

    # Adjust the start date to the first Monday
    start_date_m = start_date + timedelta(days=(7 - Mon_difference))
    start_date_t = start_date + timedelta(days=(7 - Thurs_difference))
    
    # Initialize the array of dates
    initialization_mon = []
    initialization_thurs = []
    
    # Increment by 7 days to get subsequent Mondays and Thursdays
    for i in range(0, 365, 7):
        mon_date = start_date_m + timedelta(days=i)
        thurs_date = start_date_t + timedelta(days=i)
        
        # Break the loop if the year changes
        if mon_date.year != year:
            break
        
        initialization_mon.append(mon_date.strftime('%Y-%m-%d'))
        initialization_thurs.append(thurs_date.strftime('%Y-%m-%d'))


    return initialization_mon, initialization_thurs


def daily_aggregate(data):
    """
    Aggregate data based on daily intervals.

    Parameters:
    - data (xarray.DataArray): The input data array containing a 'step' dimension.

    Returns:
    - xarray.DataArray: A new data array with daily averages along the 'step' dimension.
    
    """
    days = data['step'] // pd.to_timedelta('1D')
   
    return data.groupby(days).mean(dim='step')

def get_step00(dd):
    """
    Select the 00UTC steps for accumulated daily precipitation
    Parameter
    - dd xarray with dimension step, time, member, lat, lon

    Returns:
    - xarray with 46 steps 

    """
    steps_to_select = dd.step[::4]
    dd_to_day =dd.sel(step=steps_to_select)
    # remove the first step
    return dd_to_day.isel(step=slice(1, None))
    



def wind_speed(u, v):
    """Compute the wind speed from u and v-components.

    Parameters
    ----------
    u : Wind component in the X (East-West) direction
    v : Wind component in the Y (North-South) direction

    Returns
    -------
    wind speed:  Speed of the wind (sqrt(u**2 + v**2))

    """
    return np.hypot(u, v)


def denormalize(data, normalized_mean, normalized_std):
    """
    Un-normalizes the data based on the original data statistics.
    
    Parameters:
    data (numpy array): The normalized data to be un-normalized.
    normalized_mean (numpy array): mean
    normalized_std (numpy array): std
    
    Returns:
    numpy array: The un-normalized data.
    """
  
    
    unnormalized_data = data * normalized_std + normalized_mean
    
    return unnormalized_data


def load_pkl(output_path, name_f):
    with open(
        os.path.join(
            output_path, f"{name_f}.pkl"
        ),
        "rb",
    ) as f:
        data = pickle.load(f)
    return data




def down_sample(img, scale):
    if not isinstance(img, torch.Tensor):
        img = torch.from_numpy(img)
    scale = int(scale)
    shape = (np.array(img.shape[-2:]) // scale).astype(int)
   # shape = tuple((np.array(img.shape[-2:]) // scale).astype(int))
    
    # Convert shape elements to Python int for compatibility
    shape = tuple(int(dim) for dim in shape)
    
    img = [F_trafo.resize(i, tuple(shape), interpolation=F_trafo.InterpolationMode.BICUBIC)
           for i in img]
    img = torch.stack([F_trafo.resize(i, [64, 64], interpolation=F_trafo.InterpolationMode.NEAREST)
                       for i in img])
    return img

def create_xarray(data, lat, lon, dims):
    """
    Create an xarray DataArray from the provided data, latitude, and longitude.

    Parameters:
    - data: The data to convert to a DataArray.
    - lat: Latitude coordinates.
    - lon: Longitude coordinates.
    - dims: The dimension names for the DataArray.

    Returns:
    - xr.DataArray: The created DataArray with appropriate coordinates and dimensions.
    """
    return xr.DataArray(data,
                        coords={'lat': lat, 'lon': lon},
                        dims=dims)