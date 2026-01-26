import xarray as xr; 
import numpy as np; 
import pandas as pd; 
import intake
import matplotlib.pyplot as plt; 
import sys, os, fsspec, time; 
from pathlib import Path

def import_dependencies():
    # go to top of the repository
    current_file = Path(__file__).resolve()
    project_root = current_file.parent.parent.parent
    print( project_root )
    sys.path.append( str(project_root) + '/dependencies/pyMannKendall/' ) 

import_dependencies()
import pymannkendall as pmk


'''
DATA ACCESS: LOCATE WHERE DATASETS ARE AND LOAD INTAKE OBJECTS
'''

# Load access to eerie catalog
catalog_url = 'https://raw.githubusercontent.com/eerie-project/intake_catalogues/main/eerie.yaml'
eerie_cat = intake.open_catalog( catalog_url )
local_copy = 'dkrz.disk.model-output.icon-esm-er.'

# subfolders within the catalogue that we'll access
native_historical = 'hist-1950.v20240618.ocean.native.'
native_future = 'highres-future-ssp245.v20240618.ocean.native.'

# turn catalogue entries into dask objects
historical_2d = eerie_cat[ local_copy + native_historical + '2d_monthly_mean' ].to_dask()
future_2d = eerie_cat[ local_copy + native_future + '2d_monthly_mean' ].to_dask()


'''
DATA PRE-PROCESSING: SPATIAL SUBSETTING, YEARLY AVERAGES, ETC.
'''

big_window = { 'x':[-90,-70], 'y':[-25,2] }

coarse_x = np.arange( big_window['x'][0], 
                      big_window['x'][1], 
                      0.25 ) 

coarse_y = np.arange( big_window['y'][0], 
                      big_window['y'][1], 
                      0.25 )


def subselect_region( xr_obj ):
    # subselect native grid onto a smaller region

    # create window using the object's coordinates
    w_on_x = ( xr_obj['lon'] > big_window['x'][0] ) \
                     * ( xr_obj['lon'] < big_window['x'][1] );
    w_on_y = ( xr_obj['lat'] > big_window['y'][0] ) \
                     * ( xr_obj['lat'] < big_window['y'][1] )
    large_mask = ( w_on_x * w_on_y ).compute()
    
    # subselect data
    sub_obj =  xr_obj.isel( ncells = large_mask )
    
    return sub_obj

def get_yearly_value( xr_obj ): 
    # use this function to remove nans and compute yearly averages
    
    if ~isinstance( xr_obj, xr.DataArray ):
        # Make sure that you've fed this a dataarray, and not a dataset
        # a dataset would take forever to compute
        warning_is = 'Object fed to get_yearly_value is not an xr.DataArray.'
        warning_is += ' It is instead a ' + str( type( xr_obj ) )
        #raise ValueError( warning_is )

    # Mask out landpoints where values are exactly 0
    xr_obj = xr_obj.where( xr_obj.isel( time = 0 ) != 0 )

    # Compute yearly averages
    yearly_obj = xr_obj.groupby('time.year').mean().persist()
    
    return yearly_obj 

def get_nearby_nodes( target_point, datacoords, radius = 15, mask = None ):
    # Compute distance in km between target_point and datacoords. 
    # Then save locations at a distance < radius.
    
    xt = target_point[0]; yt = target_point[1]; # lon lat of target location

    xd = datacoords['lon']; yd = datacoords['lat'];

    # normalizing factor for longitude difference
    xnorm = 110 * np.cos( yt / 180 * np.pi )
    # compute distances
    distance = np.sqrt( ( ( xd - xt )*xnorm) ** 2 + ( 110* ( yd - yt ) ) ** 2 )
    # get indices where value is true
    where_true = np.asarray( distance < radius ).nonzero()[0]

    if mask is not None:
        # Apply mask. Mask should have the indices of places that are nans (land)
        where_true = np.setdiff1d( where_true, mask )
    
    return where_true


'''
FUNCTIONS NEEDED TO ACTUALLY COMPUTE TRENDS
'''


def coarsened_trends( data , time_dim = 'year' , radius = 15 ):
    # Use pmk to compute regional trends on [x_target, y_target] locations
    
    # x_target and y_target are each 1D vectors
    x_target = coarse_x; 
    y_target = coarse_y; 

    # Make landmask:
    land_items = np.asarray( np.isnan( data.isel( { time_dim : 0 } ) ) ).nonzero()[0]
    
    # Dictionary made up of empty arrays to store results
    mat_format = lambda : np.nan * np.ones( [len( y_target ), len( x_target )] )
    
    results = { 'slope': mat_format(), 
                'significant' : mat_format() ,
                'intercept' : mat_format() }
    
    # Start iterating through locations in coarse grid
    for xx in range( len( x_target ) ):
        
        if np.mod( xx, 10 ) == 0:
            print( 'Cycling through row number ' + str( xx ) ) 
        
        for yy in range( len( y_target ) ):
            
            # location for this iteration
            xloc = x_target[xx]; 
            yloc = y_target[yy]; 
            
            # get data to be used
            snodes = get_nearby_nodes( [xloc, yloc], data, radius = radius, mask = land_items )
            
            if len( snodes ) < 2:
                # means there's no available time series here
                pass
            else:
                # extract data within radius
                nearby_data = data.isel( ncells = snodes )
            
                # now compute the trend and save in matrices
                trend = pmk.regional_test( nearby_data.values )
                results['slope'][yy,xx] = trend.slope
                results['significant'][yy,xx] = trend.h
                results['intercept'][yy,xx] = trend.intercept
    
    return results


def reformat_results( result_dict ):
    # Reformat the results dictionary to become an xr.Dataset
    results = xr.Dataset()
    
    for var in result_dict.keys():
        results[ var ] = xr.DataArray( data = result_dict[ var ], 
                dims = ('lat','lon'), 
                coords = {'lat':coarse_y, 'lon':coarse_x } )
    
    return results

def operate_on_variable( data , period ):
    # Go through all the necessary steps to compute trends for a given variable.
    
    # Compute yearly averages in subregion and save as numbers
    start_time = time.time()
    
    sub_data = get_yearly_value( subselect_region( data ).sel( time = period ) )
    sub_data = sub_data.persist()
    
    print( ' -- Took %s seconds to compute yearly averages. -- ' % (time.time() - start_time ) )
    
    # Compute trends
    print( 'Starting with trends now.' )
    var_trend = coarsened_trends( sub_data , radius = 15 )
    var_trend = reformat_results( var_trend )

    return var_trend


'''
SKETCH OUT THE EXECUTION OF THIS SCRIPT.
'''

def remove_depth( xr_obj ):
    if 'depth' in xr_obj.dims:
        xr_obj = xr_obj.isel( depth = 0 )
    return xr_obj
        

if __name__ == '__main__':
    # Variables to handle
    variables = ['to','sea_level_pressure']
    
    data_sources = [ historical_2d, future_2d ]
    data_labels = ['hist','ssp245']
    periods = [ slice('1980-01-01','2010-12-31'), 
                slice('2020-01-01','2050-12-31') ]
    
    for jj in range(2):

        # This level of iteration sets the period we will focus on
        timekey = data_labels[jj] 
        dask_library = data_sources[ jj ] 
        tslice = periods[jj]

        for var in variables: 
            print('Operating on ' + var + ' for period ' + timekey )

            # get data from dask object
            var_data = dask_library[ var ]

            # remove depth dimension if relevant
            var_data = remove_depth( var_data )

            # perform operations on it
            mk_results = operate_on_variable( var_data , tslice )
            filename = 'EERIE_trends_' + var + '_' + timekey + '.nc'
            mk_results.to_netcdf( filename )
            print( 'Saved trend results as ' + filename )


