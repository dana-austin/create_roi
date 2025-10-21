import shapely
import json
import math
import sys
import pandas as pd
from shapely.ops import nearest_points
import numpy as np
import re
from shapely import geometry, ops, MultiLineString, Point, LineString, GeometryCollection
import geopandas
import matplotlib.pyplot as plt
from scipy import interpolate

#Important parameters
tissue_annotation_file = sys.argv[1]
results_dir = sys.argv[2]
boundaryThickness = 2000

#takes the coordinates of two point and finds the difference
def segment_distances(x,y):
    a=np.column_stack((x,y))
    b = np.vstack([a[0,:],a[0:-1,:]])
    c = np.sqrt(np.sum((a-b) ** 2, axis=1))
    return c

#makes a perpendicular line using coordinates of points on original line
def perpendicular( a ) :
    b = np.empty_like(a)
    b[0] = -a[1]
    b[1] = a[0]
    return b

#normalize length of line
def normalize(a):
    a = np.array(a)
    return a/np.linalg.norm(a)

#find the midpoint between two lines
def midpoint(a,b):
    return geometry.Point(((a.x+b.x)/2, (a.y+b.y)/2))

#make a line connecting the midpoint of two other lines
def unit_vec(ls):
    a = np.column_stack(ls.xy) # rows = x, y pairs
    d = a[1,:] - a[0,:]
    l = np.linalg.norm(d)
    return d/l

#get all points in a linestring
def get_points_from_linestring(ls):
    return [geometry.Point(p) for p in ls.coords]

def midpoint_normal_projection(ls,length=1):
    pts = get_points_from_linestring(ls)
    c0 = pts[0:-1]
    c1 = pts[1:]
    mp = [midpoint(a,b) for a,b in zip(c0,c1)]
    n = [perpendicular(normalize((a.x-b.x, a.y-b.y))) for a,b in zip(c0,c1)]
    return [geometry.LineString((m, (m.x+nl[0]*length, m.y+nl[1]*length))) for m,nl in zip(mp,n)]

def spline_smooth(ys,ts,n_interior_knots):
    qs = np.linspace(0, 1, n_interior_knots+2)[1:-1]
    knots = np.quantile(ts, qs)
    tck = interpolate.splrep(ts, ys, t=knots, k=3)
    ys_smooth = interpolate.splev(ts, tck)
    return ys_smooth

def spline_smooth_linestring(s):
#   print('ssl',type(g))
    x = s.xy[0]
    y = s.xy[1]
    t = np.cumsum(segment_distances(x,y))
    xs = spline_smooth(x,t,60)
    ys = spline_smooth(y,t,60)
    return LineString(np.column_stack((xs,ys)))
    
def smooth_by_buffering(shape,pixels=1000,repeats=1):
    def b():
        nonlocal buffered
        nonlocal pixels
        buffered = buffered.buffer(pixels).buffer(-pixels);
    buffered = shape
    for _ in range(repeats):
        b()
    return buffered

def invertY(shape):
    return shapely.affinity.scale(shape,yfact=-1,origin=(0,0))

def open_linear_ring(ring,polygon,op='intersection'):
#     split = ring.intersection(polygon)
    split = getattr(ring,op,'GET')(polygon)
    if split.geom_type=='MultiLineString':
        if len(split.geoms) == 2:
            split=ops.linemerge([split.geoms[1],split.geoms[0]])
#             print('Merging')
        #else:
            #raise 'Error opening linear ring: too many intersections with polygon'
    return split

def intersection_test(projection, origin, destination):
    # projection: line projecting from origin potentially to destination
    # returns:
    #  1) bool: True if intersection was found, False otherwise
    #  2) LineString: The shorter of the projecting line, split by origin or destination lines
    #  3) float: None if the destination line was not the first intersection, else the distance along the destination where intersection occurred
     
    psplit_origin= [x for x in shapely.ops.split(projection, origin).geoms if x.length>0.01] # projection split by origin linestring
    psplit_destination = [x for x in shapely.ops.split(projection, destination).geoms if x.length>0.01] # projection split by destination linestring
    
    dest_split_shortest, output_linestring = min( (True, psplit_destination[0]), (False, psplit_origin[0]), key=lambda l:l[1].length)
    if dest_split_shortest:
        pt = np.array(output_linestring.coords[-1])
        u = unit_vec(projection)
        # make a short line extending from the intersection point in each direction along the origin projection vector to deal with floating point issues
        testline = geometry.LineString( (pt-u*0.001, pt+u*0.001) )
        dsplit = shapely.ops.split(destination, testline)
        
    dest_intersection_distance = None if not dest_split_shortest or (output_linestring.length==projection.length) else dsplit.geoms[0].length
    
    return output_linestring.length < projection.length, output_linestring, dest_intersection_distance

def create_projections_gwj_to_pia(GWJ, pia, desired_num_points=None):
    # Ensure you have valid geometries first
    geometries = [GWJ, pia]

    # Convert to object array if necessary
    geometries_array = np.array(geometries, dtype=object)
    
    bbox=geometry.GeometryCollection(geometries_array.all()).bounds
    maxlen = np.linalg.norm(( bbox[0:1], bbox[2:3] ) ) #use diagonal of the bounding box to represent max length the vector needs to be
    
    gwj_normals = midpoint_normal_projection(GWJ, maxlen)
    
    take_every_N = 1 if desired_num_points is None else max(1,math.floor(len(gwj_normals)/desired_num_points))
    
    normals_to_use = gwj_normals if take_every_N == 1 else gwj_normals[0::take_every_N]
    
    intersections = [intersection_test(n, GWJ, pia) for n in normals_to_use]
    
    valid_intersection = geometry.MultiLineString([b for a, b, c in intersections if a and c is not None])
    null_intersection = geometry.MultiLineString([b for a, b, c in intersections if not a])
    invalid_intersection = geometry.MultiLineString([b for a, b, c in intersections if a and c is None])
    
    gdf = geopandas.GeoDataFrame(geometry=[valid_intersection,invalid_intersection,null_intersection])
    gdf['edgecolor']=['green','red','magenta'] # color code the projections - green if extends to pia directly, red if intersects GWJ first
    gdf['name']=['valid', 'invalid', 'null']
    gdf['facecolor']='none'
    
    return gdf
    
# Create function for convenient visualization of geometries within geopandas GeoDataFrames
def show(this, 
         title=None,
         ax=None,
         aspect=1,
         invertY=True, 
         facecolor=None,
         edgecolor=None,
         **kwargs):
    def column_or_value(argname,value):
        nonlocal this
        nonlocal kwargs
        kwargs[argname]=this[value].values if value in this.columns else value
    
#     print(this)
    
    lookup_dict={
        'facecolor':facecolor,
        'edgecolor':edgecolor,
    }
    for name,value in lookup_dict.items():
        column_or_value(name,value)
    
    if not ax:
        fig,ax=plt.subplots(1)
        ax.set_title(title)
#         print('Created axes',fig,ax)
    elif title:
        ax.set_title(title)
#         print('Reusing axes',ax,title)
        
    this.plot(ax=ax, aspect=aspect, **kwargs)
    ylim=ax.get_ylim()
    if (invertY and ylim[1]>ylim[0]) or (not invertY and ylim[0]>ylim[1]) :
        ax.invert_yaxis()
    return ax
    
geopandas.GeoDataFrame.show = show

def merge_multipolygon(multipolygon):
    polygons = []
    for idx in range(len(multipolygon.geoms)):
        polygon = gray_matter.geoms[idx]
        polygons.append(polygon)
    
    merged_gray = shapely.ops.unary_union(polygons)
    return merged_gray

def merge_gray(gray_matter):
    columns = ['name','id', 'objectType', 'classification', 'geometry', 'facecolor', 'edgecolor', 'smoothed']
    gray = geopandas.GeoDataFrame(columns=columns, geometry='geometry')
    
    polygons = []

    for idx in range(len(gray_matter)):
        polygon = gray_matter[idx]
        polygons.append(polygon)
        merged_gray = shapely.ops.unary_union(polygons)
            
    new_row = {}
    new_row['id'] = 'Gray_Merged'
    new_row['edgecolor'] = 'gray'
    new_row['objectType'] = 'annotation'
    new_row['geometry'] = merged_gray
    gray = gray.append(pd.Series(new_row, name='Gray_Merged'))
            
    return gray

def handle_multipolygon(df, label):
    columns = ['name','id', 'objectType', 'classification', 'geometry', 'facecolor', 'edgecolor', 'smoothed']
    gray = geopandas.GeoDataFrame(columns=columns, geometry='geometry')
    
    shapes = df.loc[label]
    count = 0
    for shape in range(len(shapes)):
        if shapes.iloc[shape].geometry.type == 'MultiPolygon':
            multipolygon = shapes.iloc[shape].geometry
            for geom in range(len(multipolygon.geoms)):
                if multipolygon.geoms[geom].area < 100000:
                    continue
                else:
                    new_row = {}
                    target_id = "Gray Processed_" + str(count)
                    new_row['id'] = 'Gray Matter'
                    new_row['geometry'] = multipolygon.geoms[geom]
                    new_row['edgecolor'] = 'gray'
                    new_row['objectType'] = 'annotation'
                    new_row['facecolor'] = 'gray'
                    gray = gray.append(pd.Series(new_row, name=target_id))
                    count += 1
        else:
            new_row = {}
            target_id = "Gray Processed_" + str(count)
            new_row['id'] = 'Gray Matter'
            new_row['geometry'] = shapes.iloc[shape].geometry
            new_row['edgecolor'] = 'gray'
            new_row['facecolor'] = 'gray'
            new_row['objectType'] = 'annotation'
            gray = gray.append(pd.Series(new_row, name=target_id))
            count += 1
    return gray

def spline_smooth_gwj(select_gray, tissue_df):
    # Initialize an empty GeoDataFrame with the same columns
    columns = ['id', 'objectType', 'classification', 'geometry', 'facecolor', 'edgecolor', 'smoothed']
    gwj = geopandas.GeoDataFrame(columns=columns, geometry='geometry')
    
    try:
        for idx in range(len(select_gray)):
            target_id = 'GWJ_' + str(idx)
            gwj.loc[target_id, ['id', 'edgecolor', 'objectType']] = ['GWJ', 'red', 'annotation']
            ring = open_linear_ring(select_gray.iloc[idx].smoothed.exterior, 
                                                   tissue_df.loc['White Matter'].smoothed.buffer(boundaryThickness*0.1), 
                                                   'intersection')
            if ring.type == 'MultiLineString':
                ring = find_longest(ring)
            gwj.loc[target_id,['geometry']] = ring
            gwj.loc[target_id,['smoothed']] = spline_smooth_linestring(ring)
    
    except:
        target_id = 'GWJ'
        gwj.loc[target_id, ['id', 'edgecolor', 'objectType']] = ['GWJ', 'red', 'annotation']
        ring = open_linear_ring(select_gray.iloc[idx].smoothed.exterior, 
                                               tissue_df.loc['White Matter'].smoothed.buffer(boundaryThickness*0.1), 
                                               'intersection')
        if ring.type == 'MultiLineString':
            ring = find_longest(ring)
        gwj.loc[target_id,['geometry']] = ring
        gwj.loc[target_id,['smoothed']] = spline_smooth_linestring(ring)

    return gwj

def find_longest(linestring):
    while linestring.type == 'MultiLineString':
        longest_segment = None
        max_length = 0
        
        # Loop through each LineString in the MultiLineString
        for string in range(len(linestring.geoms)):
            length = linestring.geoms[string].length  # Get the length of the LineString
            if length > max_length:
                max_length = length
                longest_segment = linestring.geoms[string]
        
        # Set the longest segment found
        linestring = longest_segment

    return longest_segment

def find_pial_surface(selected_gray, tissue_df):
    
    columns = ['id', 'objectType', 'classification', 'geometry', 'facecolor', 'edgecolor', 'smoothed']
    pia = geopandas.GeoDataFrame(columns=columns, geometry='geometry')
    
    try:
        for idx in range(len(selected_gray)):
            target_id = 'Pial Surface' + '_' + str(idx)
            pia.loc[target_id, ['id']] = 'Pial Surface'
            pia.loc[target_id, ['edgecolor']] = 'green'
            pia.loc[target_id, ['objectType']] = 'annotation'
            ring = open_linear_ring(selected_gray.iloc[idx].smoothed.exterior, 
                                                tissue_df.loc['White Matter'].smoothed.buffer(boundaryThickness*0.1), 
                                                'difference')
            if ring.type == 'MultiLineString':
                ring = find_longest(ring)
                
            pia.loc[target_id['geometry']] = ring
            pia.loc[target_id['smoothed']] = spline_smooth_linestring(ring)
    
    except:
        target_id = 'Pial Surface'
        pia.loc[target_id, ['id']] = 'Pial Surface'
        pia.loc[target_id, ['edgecolor']] = 'green'
        pia.loc[target_id, ['objectType']] = 'annotation'
        ring = open_linear_ring(selected_gray.smoothed.exterior,
                                            tissue_df.loc['White Matter'].smoothed.buffer(boundaryThickness*0.1),
                                            'difference')
    
        if ring.type == 'MultiLineString':
                ring = find_longest(ring)
                
        pia.loc[target_id['geometry']] = ring
        pia.loc[target_id['smoothed']] = spline_smooth_linestring(ring)
        
    return pia

def get_lines_out(df, name):
    line_index = df[df['name'] == name].index[0]
    lines = df['geometry'][line_index]
    line_geoms = MultiLineString(lines.geoms)
    coordList = list(lines.geoms)

    # Use regex to match coordinates pattern
    pattern = r'\d+\.\d+ \d+\.\d+'
    matches = re.findall(pattern, str(coordList))

    # Extract matched coordinates and create Point objects
    points = []
    for match in matches:
        coords = tuple(map(float, match.split()))
        point = Point(coords)
        points.append(point)

    # Create LineString objects from the list of Point objects for each linestring
    linestrings = []
    for i in range(0, len(points), 2):
        linestring = LineString([points[i], points[i+1]])
        linestrings.append(linestring)  
    
    df = pd.DataFrame({
    'validity': name,
    'linestring': linestrings,
    'edgecolor': df.iloc[line_index]['edgecolor'],
    'facecolor': df.iloc[line_index]['facecolor'],
    })
    
    return df

def calculate_length(df):
    df['line_length'] = df.length/3.96599999

def find_boundaries(df):

    boundary_lines = geopandas.GeoDataFrame({'geometry': [], 'edgecolor': 'blue'})

    first = True
    count = 0
    threshold = 4

    for line in range(len(df)):
        if df.iloc[line]['line_length'] > 5000 or df.iloc[line]['line_length'] < 1000:
            count = count + 1
            if count >= threshold:
                if first == True: 
                    boundary_line = df.iloc[(line-count-1)].geometry
                    boundary_lines = boundary_lines.append({'geometry': boundary_line, 'edgecolor': 'blue'}, ignore_index=True)
                    first = False
                    count = 0
                if df.iloc[(line+1)]['line_length'] < 5000 and df.iloc[(line+1)]['line_length'] > 1000:
                    boundary_line = df.iloc[(line+1)].geometry
                    boundary_lines = boundary_lines.append({'geometry': boundary_line, 'edgecolor': 'blue'}, ignore_index=True)
                    first = True
                    count = 0
        else: 
            count = 0

    return boundary_lines

def find_proper_lines(df):
    
    first = True
    count = 0
    threshold = 3
    
    proper_lines = geopandas.GeoDataFrame({'geometry': [], 'edgecolor': 'yellow'})
    
    for line in range(len(df)-3):
        if 1000 < df.iloc[line+1]['line_length'] < 5000 and 1000 < df.iloc[line+2]['line_length'] < 5000 and 1000 < df.iloc[line+3]['line_length'] < 5000:
            for x in range(0,2):
                proper_line = df.iloc[(line+1+x)].geometry
                proper_lines = proper_lines.append({'geometry': proper_line, 'edgecolor': 'green'}, ignore_index=True)

    return proper_lines

# Example: assign to your GeoDataFrame if you want
def apply_colors(row):
    key = row['id'] if row['id'] in annotation_colors else row['name']
    if key in annotation_colors:
        row['facecolor'] = annotation_colors[key]['facecolor']
        row['edgecolor'] = annotation_colors[key]['edgecolor']
    return row

def plot_annotations(gdf, ax=None, aspect="equal", invertY=True, **kwargs):
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5), dpi=100)

    gdf.plot(ax=ax, aspect=aspect, **kwargs)

    ylim = ax.get_ylim()
    if (invertY and ylim[1] > ylim[0]) or (not invertY and ylim[0] > ylim[1]):
        ax.invert_yaxis()

    return ax

def find_surface_proxies(df, label, operation):

    for idx in range(len(df.loc['Gray Matter'].smoothed.geoms)):
        target_id = label + '_' + str(idx)
        df.loc[target_id,['id']] = label
        df.loc[target_id,['geometry']] = open_linear_ring(df.loc['Gray Matter'].smoothed.geoms[idx].exterior, df.loc['White Matter'].smoothed.buffer(boundaryThickness*0.1), operation)
        # perform spline-based smoothing and set the result in the dataframe
        if df.loc[target_id].geometry.geom_type == 'MultiLinestring':
            for x in range(len(tissue.loc[target_id].geometry.geoms)):
                try:
                    df.loc[target_id,['smoothed']]= spline_smooth_linestring(df.loc[target_id].geometry.geoms[x])
                except Exception as e:
                    print(f"Invalid multilinestring: {df.loc[target_id].geometry}")
                    continue

def process_gwj_buffer(tissue, boundaryThickness):
    """
    Buffer GWJ lines and intersect with Gray Matter and White Matter
    to define deepGray and superficialWhite regions.
    """
    gwj_rows = tissue.loc[tissue['id'] == 'GWJ']

    wm_geom = tissue.loc['White Matter'].geometry
    wm_smoothed = tissue.loc['White Matter'].smoothed

    gm_geoms = tissue.loc['Gray Matter'].smoothed.geoms

    for idx, (_, gwj_row) in enumerate(gwj_rows.iterrows()):
        # Buffer GWJ line
        zone_target_id = f'GWJ_zone_{idx}'
        tissue.loc[zone_target_id, 'id'] = 'GWJ_zone'

        buffered_geom = gwj_row.geometry.buffer(boundaryThickness)
        tissue.loc[zone_target_id, 'geometry'] = buffered_geom

        # Intersect with Gray Matter
        for x, gm_geom in enumerate(gm_geoms):
            if gm_geom.overlaps(buffered_geom):
                gray_target_id = f'deepGray_{x}_{idx}'
                tissue.loc[gray_target_id, ['id','geometry','smoothed']] = [
                    'deepGray',
                    gm_geom.intersection(buffered_geom),
                    gm_geom.intersection(buffered_geom)
                ]

        # Intersect with White Matter
        if wm_geom.overlaps(buffered_geom):
            white_target_id = f'superficialWhite_{idx}'
            intersection_geom = wm_smoothed.intersection(buffered_geom)
            tissue.loc[white_target_id, ['id','geometry','smoothed']] = [
                'superficialWhite',
                intersection_geom,
                intersection_geom
            ]

def safe_open_linear_ring(poly, smoothed_geom, mode):
    """Wrapper to ensure open_linear_ring always returns a tuple (geometry, smoothed)."""
    result = open_linear_ring(poly, smoothed_geom, mode)
    if isinstance(result, tuple):
        return result
    else:
        return result, result  # if only one geometry returned, use it for both

def process_gwj_zone_flat(gwj_row, wm_geoms, gm_geoms, idx):
    """
    Process a single GWJ_zone row and create intersections with
    White Matter and Gray Matter geometries.
    """
    target_base = f'GWJ-W_{idx}'

    # Prepare GWJ geometries as a list of Polygon exteriors
    if gwj_row.geometry.geom_type == 'Polygon':
        gwj_polys = [gwj_row.geometry.exterior]
    else:  # MultiPolygon
        gwj_polys = [poly.exterior for poly in gwj_row.geometry.geoms]

    # Flatten WM loop: iterate over all GWJ polys and all WM geoms
    for poly_idx, poly_exterior in enumerate(gwj_polys):
        for wm_idx, wm_geom in enumerate(wm_geoms):
            target_id = f'{target_base}_{poly_idx}_{wm_idx}' if len(wm_geoms) > 1 or len(gwj_polys) > 1 else target_base
            new_geom, new_smoothed = safe_open_linear_ring(poly_exterior, wm_geom, 'intersection')
            tissue.loc[target_id, ['id','geometry','smoothed']] = ['GWJ-W', new_geom, new_smoothed]

    # Flatten GM loop: iterate over all GWJ polys and all GM geoms
    for poly_idx, poly_exterior in enumerate(gwj_polys):
        for gm_idx, gm_geom in enumerate(gm_geoms):
            if gm_geom.overlaps(poly_exterior):
                target_id = f'GWJ-G_{gm_idx}_{poly_idx}' if len(gwj_polys) > 1 else f'GWJ-G_{gm_idx}'
                new_geom, new_smoothed = safe_open_linear_ring(poly_exterior, gm_geom, 'intersection')
                tissue.loc[target_id, ['id','geometry','smoothed']] = ['GWJ-G', new_geom, new_smoothed]

# Define color mapping dictionary
annotation_colors = {
    # Facecolors
    'superficialWhite': {'facecolor': 'blue', 'edgecolor': 'none'},
    'deepGray': {'facecolor': 'green', 'edgecolor': 'none'},
    'Gray Matter': {'facecolor': 'gray', 'edgecolor': 'none'},
    'White Matter': {'facecolor': 'pink', 'edgecolor': 'none'},
    # Edgecolors
    'GWJ': {'facecolor': 'none', 'edgecolor': 'red'},
    'GWJ-W': {'facecolor': 'none', 'edgecolor': 'blue'},
    'GWJ-G': {'facecolor': 'none', 'edgecolor': 'black'},
    'PialSurface': {'facecolor': 'none', 'edgecolor': 'green'},
}

#Load the geojson file into geopandas
tissue=geopandas.read_file(tissue_annotation_file)

#Pull the name of each annotation out of the classification dict and store in the id column
get_name = lambda x: json.loads(x['classification'])['name']
tissue['name'] = tissue.apply(get_name, axis=1)
tissue.loc[tissue['name'] == 'Gray Matter', 'id'] = 'Gray Matter'
tissue.loc[tissue['name'] == 'White Matter', 'id'] = 'White Matter'

#Set the index as name to more easily manipulate geometries by category
tissue = tissue.set_index('name')

#Smooth all annotations in the tissue df to reduce noise
tissue['smoothed']=tissue.geometry.apply(lambda l:smooth_by_buffering(l,repeats=3))

#Handle gray matter annotation if it is a multipolygon
if tissue.loc['Gray Matter', 'smoothed'].geom_type == 'MultiPolygon':
    tissue.loc['Gray Merged','smoothed']= merge_multipolygon(tissue.loc['Gray Matter', 'smoothed'])
    tissue.loc['Gray Merged','facecolor'] = 'gray'
    tissue.loc['Gray Merged','edgecolor'] = 'none'

#Trim the white matter annotation by the new boundaries of the smoothed gray matter annotation
wm_difference = tissue.loc['White Matter', 'smoothed'].difference(tissue.loc['Gray Merged','smoothed'])
tissue.loc['White Matter','smoothed']= wm_difference

#Make 'smoothed' the column used for default geometry operations (like displaying)
tissue = tissue.set_geometry('smoothed')

# Save a figure showing the smoothed annotations
tissue = tissue.apply(apply_colors, axis=1)
ax = plot_annotations(
    tissue,
    facecolor=tissue["facecolor"],
    edgecolor="black",
    linewidth=1
)
ax.axis("off")
plt.savefig(f"{results_dir}/smoothed_annotations.png", bbox_inches="tight", pad_inches=0, metadata=None)

# Find gray-white junction and use splines to smooth further
find_surface_proxies(tissue, 'GWJ', 'intersection')
# find "pial surface" as the portion of the exterior line of gray matter that does not intersect with a minimally expanded white matter
find_surface_proxies(tissue, 'PialSurface', 'difference')

# buffer the GWJ line and intersect with gray matter and white matter to define superficial white and deep gray regions
process_gwj_buffer(tissue, boundaryThickness)

# Precompute GWJ_zone rows and WM/GM geometries
gwj_rows = tissue.loc[tissue['id'] == 'GWJ_zone']
wm_geoms = tissue.loc['White Matter'].smoothed.geoms
gm_geoms = tissue.loc['Gray Matter'].smoothed.geoms

# Process all GWJ_zone rows
for idx, (_, gwj_row) in enumerate(gwj_rows.iterrows()):
    process_gwj_zone_flat(gwj_row, wm_geoms, gm_geoms, idx)

# Remove rows where both 'geometry' and 'smoothed' are None/empty
tissue = tissue[~(
    ((tissue['geometry'].isna()) | (tissue['geometry'].is_empty)) &
    ((tissue['smoothed'].isna()) | (tissue['smoothed'].is_empty))
)].copy()

tissue = tissue.apply(apply_colors, axis=1)

# Save figure of GWJ outlines

fig,(a1,a2) = plt.subplots(1,2,figsize=(15,8))

tissue.loc[tissue['id'].isin(['Gray Matter','White Matter','deepGray','superficialWhite'])].show(ax=a1, alpha=0.2, facecolor='facecolor',edgecolor='edgecolor')
tissue.loc[tissue['id'].isin(['GWJ','GWJ-W','GWJ-G','PialSurface'])].show(ax=a1,alpha=1,facecolor='none',edgecolor='edgecolor')

tissue.loc[tissue['id'].isin(['deepGray','superficialWhite'])].show(ax=a2,title='GWJ closeup',alpha=0.2,facecolor='facecolor',edgecolor='edgecolor')
tissue.loc[tissue['id'].isin(['GWJ','GWJ-W','GWJ-G'])].show(ax=a2,alpha=1,facecolor='none',edgecolor='edgecolor')

# using the smoothed GWJ, find normal vectors 
gdf = geopandas.GeoDataFrame(geometry=[])
gdf['edgecolor']=[]
gdf['name']=[]
gdf['facecolor']=[]

for idx in range(len(tissue.loc[tissue['id'] == 'GWJ'])): 
    GWJ = tissue.loc[tissue['id'] == 'GWJ'].iloc[idx].smoothed
    pia = tissue.loc[tissue['id'] == 'PialSurface'].iloc[idx].smoothed

    temp_df = create_projections_gwj_to_pia(GWJ, pia, 200)
    if idx == 0:
        first_addition = gdf.append(temp_df, ignore_index=True)
    if idx > 0:
        merged = first_addition.append(temp_df, ignore_index=True)

valid_line_list = get_lines_out(merged, 'valid')
invalid_line_list = get_lines_out(merged, 'invalid')
null_line_list = get_lines_out(merged, 'null')

all_lines=pd.concat([valid_line_list,invalid_line_list,null_line_list]).set_index('validity')
cortical_lines = geopandas.GeoDataFrame(all_lines, geometry=all_lines['linestring'])

validity_test_lines = pd.concat([valid_line_list,invalid_line_list]).set_index('validity')
vtl_gdf = geopandas.GeoDataFrame(validity_test_lines, geometry=validity_test_lines['linestring'])