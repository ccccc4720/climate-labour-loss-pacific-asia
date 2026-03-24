import os
import glob
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
from scipy.stats import linregress
import matplotlib.patches as mpatches

population_path = r"..\data\Population"
csv_path = r"..\data\all_weather_stations_comprehensive.csv"
target_files_keywords = ["jpn", "kor", "twn", "sgp"]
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
        print(f"Warning: TIFF for '{keyword}' not found, skipping.")
if not tif_files:
    raise FileNotFoundError("No target region TIFF files found.")
bounds_list, arr_list, res_list = [], [], []
for tif in tif_files:
    with rasterio.open(tif) as src:
        bounds_list.append(src.bounds)
        arr = src.read(1).astype(float)
        arr[arr < 0] = 0
        arr_list.append(arr)
        res_list.append(src.res)
min_lon = min(b.left for b in bounds_list)
max_lon = max(b.right for b in bounds_list)
min_lat = min(b.bottom for b in bounds_list)
max_lat = max(b.top for b in bounds_list)
res_x = min(abs(r[0]) for r in res_list)
res_y = min(abs(r[1]) for r in res_list)
n_cols = int(np.ceil((max_lon - min_lon) / res_x))
n_rows = int(np.ceil((max_lat - min_lat) / res_y))
merged_array = np.zeros((n_rows, n_cols), dtype=float)
for arr, bounds, res in zip(arr_list, bounds_list, res_list):
    col_off = int(round((bounds.left - min_lon) / res_x))
    row_off = int(round((max_lat - bounds.top) / res_y))
    arr_rows, arr_cols = arr.shape
    merged_array[row_off:row_off+arr_rows, col_off:col_off+arr_cols] += arr

stations_df = pd.read_csv(csv_path)
if not {'Longitude', 'Latitude', 'Station'}.issubset(stations_df.columns):
    raise ValueError("'Longitude', 'Latitude', 'Station' fields required in CSV.")

def weighted_linregress(x, y, w):
    w_sum = np.sum(w)
    x_bar = np.sum(w * x) / w_sum
    y_bar = np.sum(w * y) / w_sum
    slope = np.sum(w * (x - x_bar) * (y - y_bar)) / np.sum(w * (x - x_bar) ** 2)
    intercept = y_bar - slope * x_bar
    y_pred = slope * x + intercept
    ss_tot = np.sum(w * (y - y_bar) ** 2)
    ss_res = np.sum(w * (y - y_pred) ** 2)
    r_squared = 1 - ss_res / ss_tot if ss_tot != 0 else 0
    mean_xy = np.mean(np.concatenate([x, y]))
    mean_xy = mean_xy if mean_xy != 0 else 1

    rmse = np.sqrt(np.sum(w * (y - y_pred) ** 2) / w_sum) / np.mean(y)
    mae = np.sum(w * np.abs(y - y_pred)) / w_sum / np.mean(y)
    bias = np.sum(w * (y - x)) / w_sum / np.mean(y)
    stddev = np.sqrt(np.sum(w * (y - y_bar) ** 2) / w_sum) / np.mean(y)
    
    sum_w = np.sum(w)

    mean_x_w = x_bar
    mean_y_w = y_bar

    delta_x = x - mean_x_w
    delta_y = y - mean_y_w

    cov_xy_w = np.dot(w, delta_x * delta_y) / sum_w
    var_x_w = np.dot(w, delta_x ** 2) / sum_w
    var_y_w = np.dot(w, delta_y ** 2) / sum_w

    r_w = cov_xy_w / np.sqrt(var_x_w * var_y_w)
    corr = r_w
    
    mean_ratio = (np.sum(w * y) / w_sum) / (np.sum(w * x) / w_sum) if np.sum(w * x) != 0 else np.nan
    
    p = 2
    bm = (
        ((0 - rmse) ** p +
         (0 - bias) ** p +
         (1 - stddev) ** p +
         (1 - corr) ** p +
         (1 - mean_ratio) ** p) / 5
    ) ** (1/p)
    return slope, intercept, r_squared, rmse, mae, bias, stddev, corr, mean_ratio, bm

def get_patch_population(lat, lon, arr, min_lon, max_lat, res_x, res_y):
    lon_min = round(lon * 10) / 10.0 - 0.05
    lon_max = lon_min + 0.1
    lat_min_ = round(lat * 10) / 10.0 - 0.05
    lat_max_ = lat_min_ + 0.1
    col_start = int(np.floor((lon_min - min_lon) / res_x))
    col_end = int(np.ceil((lon_max - min_lon) / res_x))
    row_start = int(np.floor((max_lat - lat_max_) / res_y))
    row_end = int(np.ceil((max_lat - lat_min_) / res_y))
    col_start = max(col_start, 0); col_end = min(col_end, arr.shape[1])
    row_start = max(row_start, 0); row_end = min(row_end, arr.shape[0])
    patch = arr[row_start:row_end, col_start:col_end]
    pop_sum = np.nansum(patch)
    return patch, pop_sum

results = []
for i, row in stations_df.iterrows():
    Station = row["Station"]
    patch, pop_sum = get_patch_population(
        row["Latitude"], row["Longitude"], merged_array, min_lon, max_lat, res_x, res_y)
    results.append({"Station": Station, "population_sum": pop_sum})
df_result = pd.DataFrame(results)
stations_merged = pd.merge(stations_df, df_result, on='Station', how='left')

def infer_lfpr(station):
    s = station.lower()
    taiwan_stations = {
        'keelung', 'tamsui', 'hsinchu', 'taichung', 'chiayi', 'yilan',
        'dawu', 'hengchun', 'hualien', 'taipei', 'banqiao', 'tainan'
    }
    japan_stations = {
        'osaka', 'fukuoka', 'sapporo', 'kagoshima', 'naze', 'niigata', 'sendai',
        'naha', 'tokyo', 'nagoya', 'hiroshima'
    }
    korea_stations = {
        'incheon', 'suwon', 'jeju', 'mokpo', 'pohang', 'gangneung',
        'daegwallyeong', 'sokcho', 'bukgangneung', 'seoul', 'gwangju', 'busan'
    }
    singapore_stations = {'changi', 'choa chu kang'}
    if s in singapore_stations:
        return 67.6
    elif s in japan_stations:
        return 63.3
    elif s in korea_stations:
        return 64.8
    elif s in taiwan_stations:
        return 59.1
    else:
        return float('nan')

stations_merged["Labour force participation rate"] = stations_merged["Station"].apply(infer_lfpr)

yearly_df = pd.read_csv(r"..\data\yearly_statistics_2014_2023.csv")

koppen_map = pd.read_csv(csv_path)[['Station', 'Koppen_code']]
koppen_map['Koppen_class'] = koppen_map['Koppen_code'].astype(str).str[0]
koppen_map = koppen_map[['Station', 'Koppen_class']]
yearly_df_koppen = yearly_df.merge(
    stations_merged[['Station', 'population_sum', 'Labour force participation rate']],
    left_on='City', right_on='Station', how='left')
yearly_df_koppen = yearly_df_koppen.merge(koppen_map, left_on='City', right_on='Station', how='left')
yearly_df_koppen = yearly_df_koppen[yearly_df_koppen['data type'].isin(['Observation','ERA5-Land'])].copy()
yearly_df_koppen['Loss fraction_sum'] = pd.to_numeric(yearly_df_koppen['Loss fraction_sum'], errors='coerce')
yearly_df_koppen['Year'] = pd.to_numeric(yearly_df_koppen['Year'], errors='coerce')
yearly_df_koppen = yearly_df_koppen.dropna(subset=['Loss fraction_sum', 'Year'])
obs_df = yearly_df_koppen[yearly_df_koppen['data type']=='Observation'][['City','Year','Loss fraction_sum','Koppen_class','population_sum','Labour force participation rate']]
era_df = yearly_df_koppen[yearly_df_koppen['data type']=='ERA5-Land'][['City','Year','Loss fraction_sum','Koppen_class']]
regression_df = obs_df.merge(era_df, on=['City','Year','Koppen_class'], suffixes=('_obs','_era'))
regression_df = regression_df.copy()
regression_df['weighted_factor'] = regression_df['population_sum'] * regression_df['Labour force participation rate'] / 100

lcz_map = pd.read_csv(csv_path)[['Station', 'LCZ_Urban_total']]
lcz_map['LCZ_Type'] = np.where(lcz_map['LCZ_Urban_total']>0.5, "Urban", "Natural Cover")
yearly_df_lcz = yearly_df.merge(
    stations_merged[['Station', 'population_sum', 'Labour force participation rate']],
    left_on='City', right_on='Station', how='left')
yearly_df_lcz = yearly_df_lcz.merge(lcz_map, left_on='City', right_on='Station', how='left')
yearly_df_lcz = yearly_df_lcz[yearly_df_lcz['data type'].isin(['Observation','ERA5-Land'])].copy()
yearly_df_lcz['Loss fraction_sum'] = pd.to_numeric(yearly_df_lcz['Loss fraction_sum'], errors='coerce')
yearly_df_lcz['Year'] = pd.to_numeric(yearly_df_lcz['Year'], errors='coerce')
yearly_df_lcz = yearly_df_lcz.dropna(subset=['Loss fraction_sum', 'Year'])
obs_df_lcz = yearly_df_lcz[yearly_df_lcz['data type']=='Observation'][['City','Year','Loss fraction_sum','LCZ_Type','population_sum','Labour force participation rate']]
era_df_lcz = yearly_df_lcz[yearly_df_lcz['data type']=='ERA5-Land'][['City','Year','Loss fraction_sum','LCZ_Type']]
regression_df_lcz = obs_df_lcz.merge(era_df_lcz, on=['City','Year','LCZ_Type'], suffixes=('_obs','_era'))
regression_df_lcz = regression_df_lcz.copy()
regression_df_lcz['weighted_factor'] = regression_df_lcz['population_sum'] * regression_df_lcz['Labour force participation rate'] / 100

horizontal_spacing = 0.25  
vertical_spacing = 0.3    

fig = plt.figure(figsize=(18, 12), dpi=300)

gs = gridspec.GridSpec(2, 3, width_ratios=[0.55, 0.55, 0.55], 
                       wspace=horizontal_spacing, hspace=vertical_spacing)

axis_ranges = {
    'A': (300, 1500),
    'C': (0, 1300),
    'D': (0, 300),
    'Urban': (0, 1300),
    'Natural Cover': (0, 1200)
}

koppen_classes = ['A', 'C', 'D']
koppen_climate = ['Tropical', 'Temperate','Continental']
koppen_index = ['(b)','(c)','(d)' ]
for idx, koppen in enumerate(koppen_classes):
    sub = regression_df[regression_df['Koppen_class']==koppen]
    if len(sub) < 2:
        continue
    
    ax = fig.add_subplot(gs[0, idx])  
    print(idx)
    xy_min, xy_max = axis_ranges[koppen]
    ax.set_xlim(xy_min, xy_max)
    ax.set_ylim(xy_min, xy_max)
    
    x_ticks = np.linspace(xy_min, xy_max, 3)
    y_ticks = np.linspace(xy_min, xy_max, 3)
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    
    ax.spines[['right', 'top']].set_visible(False)
    
    ax.plot([max(0, xy_min), xy_max], [max(0, xy_min), xy_max], '--', color='gray', lw=2, alpha=0.6, zorder=1)
    
    sizes = np.clip(sub['weighted_factor']/np.nanmax(sub['weighted_factor'])*300, 10, 300)
    ax.scatter(sub['Loss fraction_sum_obs'], sub['Loss fraction_sum_era'],
               s=sizes, color='#8c8c8c', alpha=0.65, edgecolor='k', label='Weighted data', zorder=2)
    
    slope, intercept, r_squared, rmse, mae, bias, std_err, corr, mean_ratio, bm = weighted_linregress(sub['Loss fraction_sum_obs'], sub['Loss fraction_sum_era'], sub['weighted_factor'])
    
    xline = np.linspace(xy_min, xy_max, 100)
    ax.plot(xline, slope*xline + intercept, 'k', lw=2, label='Fit', zorder=3)
    ax.set_xlabel('Observation', fontsize=18)
    ax.set_ylabel('ERA5-Land', fontsize=18)
    n = len(sub)
    eq = f'$y = {slope:.2f}x {intercept:+.2f}$\n$R^2 = {r_squared:.2f}$\n$n={n}$'
    ax.text(0.05, 0.95, eq, transform=ax.transAxes, fontsize=14, 
            verticalalignment='top')
    ax.set_title(f'{koppen_index[idx]} Köppen Class {koppen} ({koppen_climate[idx]})', fontsize=17, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.tick_params(labelsize=16)

ax_table = fig.add_subplot(gs[1, 0])
ax_table.axis('off')  

ax_table.spines[['right', 'top']].set_visible(False)

country_lfpr_data = [
    ['Region', 'LFPR (%)'],
    ['Singapore', '67.6'],
    ['Taiwan', '59.1'],
    ['Korea', '64.8'],
    ['Japan', '63.3']    
]

table = ax_table.table(cellText=country_lfpr_data[1:], 
                       colLabels=country_lfpr_data[0],
                       cellLoc='center',
                       loc=[0.05,0.1],
                       colWidths=[0.6, 0.4])

table.auto_set_font_size(False)
table.set_fontsize(20)  
table.scale(1, 2)

for i in range(len(country_lfpr_data[0])):
    table[(0, i)].set_facecolor('#E6E6E6')
    table[(0, i)].set_text_props(weight='bold', fontsize=22)

for key, cell in table.get_celld().items():
    row, col = key
    cell.set_linewidth(0)  
    cell.set_edgecolor('black')
    
    if row == 0:
        cell.visible_edges = 'T'
        cell.set_linewidth(1.5)
    elif row == 1:
        cell.visible_edges = 'T'
        cell.set_linewidth(1.5)
    elif row == len(country_lfpr_data) - 1:
        cell.visible_edges = 'B'
        cell.set_linewidth(1.5)
    else:
        cell.visible_edges = ''

lcz_types = ['Urban', 'Natural Cover']
lcz_index = ['(e)','(f)' ]
for idx, lcz in enumerate(lcz_types):
    sub = regression_df_lcz[regression_df_lcz['LCZ_Type']==lcz]
    if len(sub) < 2:
        continue
    
    ax = fig.add_subplot(gs[1, idx + 1])  
    
    xy_min, xy_max = axis_ranges[lcz]
    ax.set_xlim(xy_min, xy_max)
    ax.set_ylim(xy_min, xy_max)
    
    x_ticks = np.linspace(xy_min, xy_max, 3)
    y_ticks = np.linspace(xy_min, xy_max, 3)
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    
    ax.spines[['right', 'top']].set_visible(False)
    
    ax.plot([max(0, xy_min), xy_max], [max(0, xy_min), xy_max], '--', color='gray', lw=2, alpha=0.6, zorder=1)
    
    sizes = np.clip(sub['weighted_factor']/np.nanmax(sub['weighted_factor'])*300, 10, 300)
    ax.scatter(sub['Loss fraction_sum_obs'], sub['Loss fraction_sum_era'],
               s=sizes, color='#8c8c8c', alpha=0.65, edgecolor='k', label='Weighted data', zorder=2)
    slope, intercept, r_squared, rmse, mae, bias, std_err, corr, mean_ratio, bm = weighted_linregress(sub['Loss fraction_sum_obs'], sub['Loss fraction_sum_era'], sub['weighted_factor'])
    
    xline = np.linspace(xy_min, xy_max, 100)
    ax.plot(xline, slope*xline + intercept, 'k', lw=2, label='Fit', zorder=3)
    ax.set_xlabel('Observation', fontsize=18)
    ax.set_ylabel('ERA5-Land', fontsize=18)
    n = len(sub)
    eq = f'$y = {slope:.2f}x {intercept:+.2f}$\n$R^2 = {r_squared:.2f}$\n$n={n}$'
    ax.text(0.05, 0.95, eq, transform=ax.transAxes, fontsize=14, 
            verticalalignment='top')
    ax.set_title(f'{lcz_index[idx]} {lcz}', fontsize=18, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.tick_params(labelsize=16)

plt.tight_layout()
plt.show()
