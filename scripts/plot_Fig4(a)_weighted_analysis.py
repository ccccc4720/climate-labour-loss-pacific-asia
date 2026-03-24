import os
import glob
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
import pandas as pd

TAIWAN_STATIONS = [
    'Keelung', 'Tamsui', 'Hsinchu', 'Taichung', 'Chiayi', 'Yilan',
    'Dawu', 'Hengchun', 'Hualien', 'Taipei', 'Banqiao', 'Tainan'
]

JAPAN_STATIONS = [
    'Osaka', 'Fukuoka', 'Sapporo', 'Kagoshima', 'Naze',
    'Niigata', 'Sendai', 'Naha', 'Tokyo', 'Nagoya', 'Hiroshima'
]

KOREA_STATIONS = [
    'Incheon', 'Suwon', 'Jeju', 'Mokpo', 'Pohang', 'Gangneung', 'Daegwallyeong',
    'Sokcho', 'Bukgangneung', 'Seoul', 'Gwangju', 'Busan'
]

SINGAPORE_STATIONS = ['Changi', 'Choa Chu Kang']

def classify_stations_by_name(df_stations):
    station_name_column = 'StationName'  
    
    if station_name_column not in df_stations.columns:
        possible_columns = ['Station_Name', 'Name', 'Station', 'site_name', 'station_name']
        for col in possible_columns:
            if col in df_stations.columns:
                station_name_column = col
                break
        else:
            print(f"Warning: Station name column not found. Available columns: {df_stations.columns.tolist()}")
            return None
    
    print(f"Using column '{station_name_column}' for station names")
    
    classified_stations = {
        'twn': pd.DataFrame(),
        'jpn': pd.DataFrame(), 
        'kor': pd.DataFrame(),
        'sgp': pd.DataFrame(),
        'unclassified': pd.DataFrame()
    }
    
    for region_key, station_list in [
        ('twn', TAIWAN_STATIONS),
        ('jpn', JAPAN_STATIONS), 
        ('kor', KOREA_STATIONS),
        ('sgp', SINGAPORE_STATIONS)
    ]:
        region_mask = df_stations[station_name_column].isin(station_list)
        classified_stations[region_key] = df_stations[region_mask].copy()
    
    all_classified_stations = TAIWAN_STATIONS + JAPAN_STATIONS + KOREA_STATIONS + SINGAPORE_STATIONS
    unclassified_mask = ~df_stations[station_name_column].isin(all_classified_stations)
    classified_stations['unclassified'] = df_stations[unclassified_mask].copy()
    
    print("\n=== Station Classification Results ===")
    region_names = {
        'twn': 'Taiwan',
        'jpn': 'Japan',
        'kor': 'Korea', 
        'sgp': 'Singapore',
        'unclassified': 'Unclassified'
    }
    
    total_stations = 0
    for region_key, df_region in classified_stations.items():
        count = len(df_region)
        total_stations += count
        if count > 0:
            print(f"{region_names[region_key]}: {count} stations")
            if region_key != 'unclassified':
                station_names = df_region[station_name_column].tolist()
                print(f"  -> {station_names}")
    
    print(f"Total: {total_stations} stations")
    
    if not classified_stations['unclassified'].empty:
        unclassified_names = classified_stations['unclassified'][station_name_column].tolist()
        print(f"Unclassified stations: {unclassified_names}")
    
    return classified_stations

def add_classified_weather_stations_to_axis(ax, df_region_stations, region_key):
    if df_region_stations.empty:
        return
    
    ax.scatter(df_region_stations['Longitude'], df_region_stations['Latitude'], 
              s=80,                    
              edgecolor='white',       
              linewidth=2,               
              facecolor='red',         
              zorder=10,               
              alpha=0.9)               
    
    region_names = {
        'jpn': 'Japan',
        'kor': 'Korea', 
        'twn': 'Taiwan',
        'sgp': 'Singapore'
    }
    print(f"Plotted {len(df_region_stations)} stations in {region_names.get(region_key, region_key)}")

def plot_population_distribution(horizontal_spacing=0.2, vertical_spacing=0.25,
                               lon_lat_ranges=None, colorbar_width=0.7, colorbar_height=0.03):
    
    population_path = r"..\data\Population"
    csv_path = r"..\data\all_weather_stations_comprehensive.csv"
    target_files_keywords = ["jpn", "kor", "twn", "sgp"]
    
    if lon_lat_ranges is None:
        lon_lat_ranges = {
            'jpn': (124, 150, 24, 48),     
            'kor': (124, 132, 30, 40),     
            'twn': (119, 123, 21, 26),     
            'sgp': (103, 105, 0.5, 2)      
        }
    
    classified_stations = None
    try:
        df_stations = pd.read_csv(csv_path)
        print(f"Successfully loaded station data: {len(df_stations)} stations")
        print(f"Columns: {df_stations.columns.tolist()}")
        
        if 'Longitude' not in df_stations.columns or 'Latitude' not in df_stations.columns:
            print("Warning: 'Longitude' or 'Latitude' column missing in CSV")
            classified_stations = None
        else:
            classified_stations = classify_stations_by_name(df_stations)
            
    except FileNotFoundError:
        print(f"Warning: Cannot find station data file: {csv_path}")
        classified_stations = None
    except Exception as e:
        print(f"Error reading station data: {e}")
        classified_stations = None
    
    all_tif_files = glob.glob(os.path.join(population_path, "*.tif"))
    tif_files = []
    
    for keyword in target_files_keywords:
        found = False
        for f in all_tif_files:
            if keyword in os.path.basename(f).lower():
                tif_files.append(f)
                found = True
                break
        if not found:
            print(f"Warning: Cannot find tif file containing '{keyword}', skipping.")
    
    if not tif_files:
        raise FileNotFoundError("No target tif files found for Japan/Korea/Taiwan/Singapore.")
    
    print(f"Found {len(tif_files)} target tif files:")
    for f in tif_files:
        print(" -", os.path.basename(f))
    
    raster_data = {}
    bounds_data = {}
    all_values = []  
    
    for tif_file in tif_files:
        with rasterio.open(tif_file) as src:
            arr = src.read(1).astype(float)
            arr[arr < 0] = 0
            
            arr_log = np.log10(arr + 1)
            
            raster_data[tif_file] = arr_log
            bounds_data[tif_file] = src.bounds
            
            valid_values = arr_log[np.isfinite(arr_log)]
            all_values.extend(valid_values.flatten())
    
    vmin = np.min(all_values)
    vmax = np.max(all_values)
    
    fig = plt.figure(figsize=(10, 22), dpi=300)
    
    gs = gridspec.GridSpec(3, 2,
                          height_ratios=[1, 1, 1],
                          width_ratios=[1, 1],
                          wspace=horizontal_spacing,
                          hspace=vertical_spacing,
                          top=0.9)
    
    region_names = {
        "jpn": "Japan",
        "kor": "Korea", 
        "twn": "Taiwan",
        "sgp": "Singapore"
    }
    
    ax_japan = fig.add_subplot(gs[0, :])
    ax_korea = fig.add_subplot(gs[1, 0])
    ax_taiwan = fig.add_subplot(gs[1, 1])
    ax_singapore = fig.add_subplot(gs[2, :])
    
    axes_info = [
        (ax_japan, "jpn"),
        (ax_korea, "kor"),
        (ax_taiwan, "twn"),
        (ax_singapore, "sgp")
    ]
    
    ims = []  
    
    for ax, region_key in axes_info:
        plot_region_with_consistent_fill(ax, raster_data, bounds_data, region_key,
                                       region_names, lon_lat_ranges, vmin, vmax, ims)
    
    if classified_stations is not None:
        print("\nPlotting classified weather stations...")
        for ax, region_key in axes_info:
            if region_key in classified_stations:
                add_classified_weather_stations_to_axis(
                    ax, classified_stations[region_key], region_key
                )
        
        if classified_stations and not classified_stations['unclassified'].empty:
            print(f"Notice: {len(classified_stations['unclassified'])} stations remain unclassified")
    
    colorbar_left = (1 - colorbar_width) / 2  
    cbar_ax = fig.add_axes([colorbar_left, 0.92, colorbar_width, colorbar_height])
    
    if ims:
        cbar = fig.colorbar(ims[0], cax=cbar_ax, orientation='horizontal')
        
        cbar.set_label('(a) Population Density (P) [1/km²]', fontsize=32, labelpad=15, fontweight='bold')
        
        def log_format_integer_superscript(x, pos=None):
            superscript_map = {
                '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴',
                '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹',
                '-': '⁻'
            }
            
            int_x = int(round(x))
            if int_x == 0:
                return '10⁰'
            else:
                exp_str = str(int_x)
                superscript = ''.join(superscript_map.get(char, char) for char in exp_str)
                return f'10{superscript}'
        
        cbar.ax.xaxis.set_major_formatter(ticker.FuncFormatter(log_format_integer_superscript))
        
        cbar.ax.xaxis.set_ticks_position('top')
        cbar.ax.xaxis.set_label_position('top')
        cbar.ax.tick_params(labelsize=22)
        
        tick_positions = np.linspace(vmin, vmax, 6)
        integer_ticks = [round(tick) for tick in tick_positions]
        integer_ticks = sorted(list(set(integer_ticks)))
        cbar.set_ticks(integer_ticks)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.9)
    plt.show()

def plot_region_with_consistent_fill(ax, raster_data, bounds_data, region_key, region_names,
                                   lon_lat_ranges, vmin, vmax, ims):
    
    matched_tif = None
    for tif_file in raster_data.keys():
        if region_key in os.path.basename(tif_file).lower():
            matched_tif = tif_file
            break
    
    if matched_tif is None:
        ax.text(0.5, 0.5, f"Data not found for {region_names[region_key]}",
                ha='center', va='center', transform=ax.transAxes, fontsize=22)
        ax.set_title(region_names[region_key], fontsize=22, pad=0.0)
        return
    
    arr_log = raster_data[matched_tif]
    bounds = bounds_data[matched_tif]
    
    ax.set_aspect('equal', adjustable='box')
    
    lon_min, lon_max, lat_min, lat_max = lon_lat_ranges.get(
        region_key,
        (bounds.left, bounds.right, bounds.bottom, bounds.top)
    )
    
    if (lon_min < bounds.left or lon_max > bounds.right or
        lat_min < bounds.bottom or lat_max > bounds.top):
        
        fill_value = vmin  
        
        full_extent = [lon_min, lon_max, lat_min, lat_max]
        
        grid_resolution = 100
        fill_array = np.full((grid_resolution, grid_resolution), fill_value)
        
        ax.imshow(fill_array, extent=full_extent, origin='upper', cmap='viridis',
                 aspect='auto', vmin=vmin, vmax=vmax, alpha=1.0, zorder=1)
    
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    im = ax.imshow(arr_log, extent=extent, origin='upper', cmap='viridis',
                  aspect='auto', vmin=vmin, vmax=vmax, zorder=2)
    ims.append(im)
    
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    
    ax.set_title(region_names[region_key], fontsize=18, fontweight='bold', pad=5)
    
    if region_names[region_key] == 'Singapore':
        ax.set_xlabel('Longitude', fontsize=32)
    elif region_names[region_key] == 'Korea':
        ax.set_ylabel('Latitude', fontsize=32)
    
    ax.spines[['right', 'top']].set_visible(False)
    
    ax.tick_params(labelsize=18)
    
    ax.grid(True, linestyle='--', alpha=0.3)
    
    lon_range = lon_max - lon_min
    lat_range = lat_max - lat_min
    
    lon_step = max(0.5, round(lon_range / 3, 1))
    lat_step = max(0.5, round(lat_range / 3, 1))
    
    lon_ticks = np.arange(lon_min, lon_max + 0.1, lon_step)
    lat_ticks = np.arange(lat_min, lat_max + 0.1, lat_step)
    
    ax.set_xticks(lon_ticks)
    ax.set_yticks(lat_ticks)

if __name__ == "__main__":
    try:
        horizontal_spacing = 0.275   
        vertical_spacing = 0.15     
        
        colorbar_width = 0.4         
        colorbar_height = 0.01       
        
        lon_lat_ranges = {
            'jpn': (124, 150, 24, 48),      
            'kor': (124, 132, 31.5, 42.5),  
            'twn': (119, 123, 21, 26),      
            'sgp': (103, 104.75, 1., 1.75)  
        }
        
        plot_population_distribution(
            horizontal_spacing=horizontal_spacing,
            vertical_spacing=vertical_spacing,
            lon_lat_ranges=lon_lat_ranges,
            colorbar_width=colorbar_width,
            colorbar_height=colorbar_height
        )
        
        print("\n=== Execution Completed ===")
        print("✓ Population distribution plotted successfully")
        print("✓ Weather stations classified and plotted in respective regions")
        print("✓ Stations allocated strictly based on predefined names")
        
    except Exception as e:
        print(f"Execution Error: {e}")
