import shapely
from shapely import geometry
from shapely.ops import polygonize
import json
import pandas as pd
import fiona
import geopandas
from geojson import Point, Feature, FeatureCollection, dump
import os
import re
from shapely import unary_union
import numpy as np

wg_dir = '/ix/jkofler/drj21/WMH_Data_Folder/LFBHE_analysis/annotations/wg/'
output_dir = '/ix/jkofler/drj21/WMH_Data_Folder/LFBHE_analysis/annotations/wm_zones/'
files = os.listdir(wg_dir)

slide_ids = [re.search(r'(slide_\d+)', filename).group(1) for filename in files if filename.startswith("slide_")]

def check_shape(input):
    try:
        if hasattr(input, 'geom_type') and input.geom_type == 'Polygon' or 'MultiPolygon':
            new_polygon = input

    except Exception as e:
        new_polygon = combine_shapes(input)
    return new_polygon

def combine_shapes(gpdf):
    try:
        # Ensure there are geometries in the GeoDataFrame
        if len(gpdf) > 0:
            # Use unary_union to combine geometries
            new_polygon = unary_union(gpdf)
            return new_polygon
        else:
            # Handle case where GeoDataFrame is empty
            return None
    except Exception as e:
        # Handle exception (you might want to log or print the exception for debugging)
        print(f"Error in combine_shapes: {e}")
        return None

get_name = lambda x: json.loads(x['classification'])['name']

for x in range(len(slide_ids)):
    try:
        wg = geopandas.read_file(wg_dir + slide_ids[x] + '_wg.geojson')
        wg['name'] = wg.apply(get_name, axis=1)
        wg = wg.set_index('name')
        graymatter = wg.loc['Gray Matter'].copy()
        whitematter = wg.loc['White Matter'].copy()

        wg.loc['white_merged'] = check_shape(wg.loc['White Matter']['geometry'])
        wg.loc['gray_merged'] = check_shape(wg.loc['Gray Matter']['geometry'])
        wg['smoothed'] = wg['geometry'].buffer(1000).buffer(-1000)
        wg.loc['superficial'] = wg.loc['white_merged']['smoothed'].intersection(wg.loc['gray_merged']['smoothed'].buffer(3965))
        wg.loc['residual'] = wg.loc['white_merged']['smoothed'].difference(wg.loc['gray_merged']['smoothed'].buffer(3965))
        wg.loc['deeperwm'] = wg.loc['residual']['geometry'].intersection(wg.loc['gray_merged']['smoothed'].buffer(3965*2))
        wg.loc['deepestwm'] = wg.loc['white_merged']['smoothed'].difference(wg.loc['gray_merged']['smoothed'].buffer(3965)).difference(wg.loc['deeperwm']['geometry'])
        desired_indices = ["superficial", "deeperwm", "deepestwm"]
        filtered_wm = wg.loc[desired_indices].copy()

        filtered_wm['id'] = np.nan
        filtered_wm['objectType'] = 'annotation'
        filtered_wm.loc['superficial', 'classification'] = 'superficial'
        filtered_wm.loc['deeperwm', 'classification'] = 'deeperwm'
        filtered_wm.loc['deepestwm', 'classification'] = 'deepestwm'
        filtered_wm.drop(columns='smoothed', inplace=True)

        path = output_dir + slide_ids[x] + "_wmzones.geojson"

        filtered_wm.to_file(path, driver="GeoJSON")
    
    except Exception as e:
        # Log the error and skip this iteration
        print(f"Error processing slide_id {slide_ids[x]}: {e}")
        continue