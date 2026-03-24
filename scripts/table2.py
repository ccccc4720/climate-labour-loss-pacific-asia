import os
import glob
import rasterio
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

population_path = r"../data/"
csv_path = r"../data/all_weather_stations_comprehensive.csv"
target_files_keywords = ["jpn", "kor", "twn", "sgp"]

all_tif_files = glob.glob(os.path.join(population_path, "*.tif"))
tif_files = []
for keyword in target_files_keywords:
    matched = [f for f in all_tif_files if keyword in os.path.basename(f).lower()]
    if matched:
        tif_files.append(matched[0])
        print(f"Keyword '{keyword}' matched file: {os.path.basename(matched[0])}")
    else:
        print(f"Warning: No tif file found for keyword '{keyword}'")
if not tif_files:
    raise FileNotFoundError("Could not find any tif files.")

bounds_list, arr_list, res_list = [], [], []
for tif in tif_files:
    with rasterio.open(tif) as src:
        bounds_list.append(src.bounds)
        arr = src.read(1).astype(float)
        arr[arr < 0] = 0
        arr_list.append(arr)
        res_list.append(src.res)

if not bounds_list:
    raise ValueError("No population tif files were successfully read.")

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
for req_col in ["Longitude", "Latitude", "Station"]:
    if req_col not in stations_df.columns:
        raise ValueError(f"CSV is missing the '{req_col}' column.")

def get_patch_population(lat, lon, arr, min_lon, max_lat, res_x, res_y):
    lon_min = round(lon * 10) / 10.0 - 0.05
    lon_max = lon_min + 0.1
    lat_min = round(lat * 10) / 10.0 - 0.05
    lat_max = lat_min + 0.1
    col_start = int(np.floor((lon_min - min_lon) / res_x))
    col_end = int(np.ceil((lon_max - min_lon) / res_x))
    row_start = int(np.floor((max_lat - lat_max) / res_y))
    row_end = int(np.ceil((max_lat - lat_min) / res_y))
    col_start = max(col_start, 0); col_end = min(col_end, arr.shape[1])
    row_start = max(row_start, 0); row_end = min(row_end, arr.shape[0])
    patch = arr[row_start:row_end, col_start:col_end]
    pop_sum = np.nansum(patch)
    return patch, pop_sum

taiwan_stations = {'keelung','tamsui','hsinchu','taichung','chiayi','yilan','dawu','hengchun','hualien','taipei','banqiao','tainan'}
japan_stations = {'osaka','fukuoka','sapporo','kagoshima','naze','niigata','sendai','naha','tokyo','nagoya','hiroshima'}
korea_stations = {'incheon','suwon','jeju','mokpo','pohang','gangneung','daegwallyeong','sokcho','bukgangneung','seoul','gwangju','busan'}
singapore_stations = {'changi','choa chu kang'}

def infer_lfpr(station):
    s = str(station).strip().lower()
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

results = []
for i, row in stations_df.iterrows():
    Station = row["Station"]
    patch, pop_sum = get_patch_population(row["Latitude"], row["Longitude"], merged_array, min_lon, max_lat, res_x, res_y)
    results.append({"Station": Station, "population_sum": pop_sum})
df_result = pd.DataFrame(results)
stations_merged = pd.merge(stations_df, df_result, on='Station', how='left')
stations_merged["Labour force participation rate"] = stations_merged["Station"].apply(infer_lfpr)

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

    rmse = np.sqrt(np.sum(w * (y - x) ** 2) / w_sum) / np.mean(x)
    mae = np.sum(w * np.abs(y - y_pred)) / w_sum / np.mean(y)
    bias = np.sum(w * (y - x)) / np.sum(w * x)
    
    stddev = np.sqrt(np.sum(w * (y - np.mean(y)) ** 2) / w_sum) / np.mean(y) / (np.sqrt(np.sum(w * (x - np.mean(x)) ** 2) / w_sum) / np.mean(x))
    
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
    p = 1
    bm = (
        (np.abs(0 - rmse) ** p +
         np.abs(0 - bias) ** p +
         np.abs(1 - stddev) ** p +
         np.abs(1 - corr) ** p +
         np.abs(1 - mean_ratio) ** p)
    ) ** (1/p)
    return slope, intercept, r_squared, rmse, mae, bias, stddev, corr, mean_ratio, bm

def unweighted_linregress(x, y):
    from sklearn.metrics import mean_squared_error, mean_absolute_error
    y_pred = np.polyval(np.polyfit(x, y, 1), x)
    mean_xy = np.mean(np.concatenate([x, y]))
    mean_xy = mean_xy if mean_xy != 0 else 1
    slope, intercept = np.polyfit(x, y, 1)
    r2 = np.corrcoef(x, y)[0,1] ** 2
    rmse = np.sqrt(mean_squared_error(y, y_pred)) / np.mean(y)
    mae = mean_absolute_error(y, y_pred) / np.mean(y)
    bias = np.mean(y - x)/ np.mean(y)
    stddev = np.std(y)/ np.std(x)
    corr = np.corrcoef(x, y)[0,1] if len(x) > 1 and np.std(x) > 0 and np.std(y) > 0 else 0
    mean_ratio = np.mean(y) / np.mean(x) if np.mean(x) != 0 else np.nan
    p = 1
    bm = (
        (np.abs(0 - rmse) ** p +
         np.abs(0 - bias) ** p +
         np.abs(1 - stddev) ** p +
         np.abs(1 - corr) ** p +
         np.abs(1 - mean_ratio) ** p)
    ) ** (1/p)
    return slope, intercept, r2, rmse, mae, bias, stddev, corr, mean_ratio, bm

yearly_stats_path = r"../data/yearly_statistics_2014_2023.csv"
yearly_df = pd.read_csv(yearly_stats_path)
koppen_map = stations_df[['Station', 'Koppen_code']].copy()
koppen_map['Koppen_class'] = koppen_map['Koppen_code'].astype(str).str[0]
koppen_map = koppen_map[['Station', 'Koppen_class']]
yearly_df_koppen = yearly_df.merge(stations_merged[['Station', 'population_sum', 'Labour force participation rate']],
                                   left_on='City', right_on='Station', how='left')
yearly_df_koppen = yearly_df_koppen.merge(koppen_map, left_on='City', right_on='Station', how='left')
yearly_df_koppen = yearly_df_koppen[yearly_df_koppen['data type'].isin(['Observation','ERA5-Land'])].copy()
yearly_df_koppen = yearly_df_koppen.dropna(subset=['Loss fraction_sum','Year'])
yearly_df_koppen['Loss fraction_sum'] = pd.to_numeric(yearly_df_koppen['Loss fraction_sum'], errors='coerce')
yearly_df_koppen['Year'] = pd.to_numeric(yearly_df_koppen['Year'], errors='coerce')

obs_df = yearly_df_koppen[yearly_df_koppen['data type']=='Observation'][
    ['City','Year','Loss fraction_sum','Koppen_class','population_sum','Labour force participation rate']]
era_df = yearly_df_koppen[yearly_df_koppen['data type']=='ERA5-Land'][
    ['City','Year','Loss fraction_sum','Koppen_class']]
regression_df = obs_df.merge(era_df, on=['City','Year','Koppen_class'], suffixes=('_obs','_era'))

regression_df = regression_df.copy()
regression_df['weighted_factor'] = regression_df['population_sum'] * regression_df['Labour force participation rate'] / 100

summary_rows = []

for idx, koppen in enumerate(['A','C','D']):
    sub = regression_df[regression_df['Koppen_class']==koppen]
    if len(sub) < 2:
        continue
    
    x = sub['Loss fraction_sum_obs'].values
    y = sub['Loss fraction_sum_era'].values
    w = sub['weighted_factor'].values
    
    slope_w, intercept_w, r2_w, rmse_w, mae_w, bias_w, stddev_w, corr_w, meanr_w, bm_w = weighted_linregress(x, y, w)
    slope_u, intercept_u, r2_u, rmse_u, mae_u, bias_u, stddev_u, corr_u, meanr_u, bm_u = unweighted_linregress(x, y)
    n = len(sub)
    
    summary_rows.append({
        'Class': f'Koppen-{koppen}',
        'Weighted': True, 'slope': slope_w, 'intercept': intercept_w, 'R2': r2_w,
        'rmse_norm': rmse_w, 'mae_norm': mae_w, 'bias': bias_w, 'stddev': stddev_w, 'corr': corr_w, 'mean_ratio': meanr_w, 'BM': bm_w, 'n': n
    })
    summary_rows.append({
        'Class': f'Koppen-{koppen}',
        'Weighted': False, 'slope': slope_u, 'intercept': intercept_u, 'R2': r2_u,
        'rmse_norm': rmse_u, 'mae_norm': mae_u, 'bias': bias_u, 'stddev': stddev_u, 'corr': corr_u, 'mean_ratio': meanr_u, 'BM': bm_u, 'n': n
    })

lcz_map = stations_df[['Station', 'LCZ_Urban_total']].copy()
lcz_map['LCZ_Type'] = np.where(lcz_map['LCZ_Urban_total'] > 0.5, "Urban", "Natural Cover")
yearly_df_lcz = yearly_df.merge(stations_merged[['Station', 'population_sum', 'Labour force participation rate']],
                                left_on='City', right_on='Station', how='left')
yearly_df_lcz = yearly_df_lcz.merge(lcz_map, left_on='City', right_on='Station', how='left')
yearly_df_lcz = yearly_df_lcz[yearly_df_lcz['data type'].isin(['Observation','ERA5-Land'])].copy()
yearly_df_lcz = yearly_df_lcz.dropna(subset=['Loss fraction_sum','Year'])
yearly_df_lcz['Loss fraction_sum'] = pd.to_numeric(yearly_df_lcz['Loss fraction_sum'], errors='coerce')
yearly_df_lcz['Year'] = pd.to_numeric(yearly_df_lcz['Year'], errors='coerce')

obs_df = yearly_df_lcz[yearly_df_lcz['data type']=='Observation'][
    ['City','Year','Loss fraction_sum','LCZ_Type','population_sum','Labour force participation rate']]
era_df = yearly_df_lcz[yearly_df_lcz['data type']=='ERA5-Land'][
    ['City','Year','Loss fraction_sum','LCZ_Type']]
regression_df = obs_df.merge(era_df, on=['City','Year','LCZ_Type'], suffixes=('_obs','_era'))
regression_df['weighted_factor'] = regression_df['population_sum'] * regression_df['Labour force participation rate'] / 100

for idx, lcz in enumerate(['Urban', 'Natural Cover']):
    sub = regression_df[regression_df['LCZ_Type']==lcz]
    if len(sub) < 2:
        continue
    
    x = sub['Loss fraction_sum_obs'].values
    y = sub['Loss fraction_sum_era'].values
    w = sub['weighted_factor'].values
    
    slope_w, intercept_w, r2_w, rmse_w, mae_w, bias_w, stddev_w, corr_w, meanr_w, bm_w = weighted_linregress(x, y, w)
    slope_u, intercept_u, r2_u, rmse_u, mae_u, bias_u, stddev_u, corr_u, meanr_u, bm_u = unweighted_linregress(x, y)
    n = len(sub)
    
    summary_rows.append({
        'Class': f'LCZ-{lcz}',
        'Weighted': True, 'slope': slope_w, 'intercept': intercept_w, 'R2': r2_w,
        'rmse_norm': rmse_w, 'mae_norm': mae_w, 'bias': bias_w, 'stddev': stddev_w, 'corr': corr_w, 'mean_ratio': meanr_w, 'BM': bm_w, 'n': n
    })
    summary_rows.append({
        'Class': f'LCZ-{lcz}',
        'Weighted': False, 'slope': slope_u, 'intercept': intercept_u, 'R2': r2_u,
        'rmse_norm': rmse_u, 'mae_norm': mae_u, 'bias': bias_u, 'stddev': stddev_u, 'corr': corr_u, 'mean_ratio': meanr_u, 'BM': bm_u, 'n': n
    })

summary_df = pd.DataFrame(summary_rows, columns=[
    'Class','Weighted','slope','intercept','R2','rmse_norm','mae_norm',
    'bias','stddev','corr','mean_ratio','BM','n'
])

summary_df['Weighted'] = summary_df['Weighted'].astype(bool)
summary_df['Class_base'] = summary_df['Class'].str.replace('Koppen-', '').str.replace('LCZ-', '')
summary_df['Weighted_sort'] = summary_df['Weighted'].apply(lambda x: 1 if x else 0)

summary_df_sorted = summary_df.sort_values(by=['Weighted_sort', 'Class_base']).drop(columns=['Class_base', 'Weighted_sort'])

new_order = ['Class', 'n', 'Weighted', 'slope', 'intercept', 'R2', 'mean_ratio', 'rmse_norm', 'mae_norm', 'bias', 'stddev', 'corr', 'BM']
summary_df_sorted = summary_df_sorted[new_order]

class_mapping = {
    'Koppen-A': 'Tropical',
    'Koppen-C': 'Temperate',
    'Koppen-D': 'Continental',
    'LCZ-Urban': 'Urban',
    'LCZ-Natural Cover': 'Natural Cover'
}
summary_df_sorted['Class'] = summary_df_sorted['Class'].map(class_mapping)

new_columns = ['Class', 'n', 'Weighted', 'Slope', 'Intercept', 'R²', 'Mean Ratio', 'nRMSE', 'nMBE', 'Bias', 'stddev', 'corr', 'Bergen metrics']
summary_df_sorted.columns = new_columns

float_cols = [col for col in new_columns if col not in ['Class', 'n', 'Weighted']]
for col in float_cols:
    summary_df_sorted[col] = summary_df_sorted[col].round(2)

print("\nLinear Regression and BergenMetric (p=2, normalized error) Summary:")
print(summary_df_sorted)

def plot_summary_table_final(df, title="Regression Summary Table"):
    plt.close('all')
    fig, ax = plt.subplots(figsize=(16, max(2, 0.4*len(df))), dpi=300)
    ax.axis('off')
    
    table_data = df.values
    col_labels = df.columns

    tbl = plt.table(
        cellText=table_data,
        colLabels=col_labels,
        cellLoc='center',
        loc='center'
    )

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(12)

    n_cols = len(col_labels)
    total_units = 1.5 + 0.5 + 1.5 + (n_cols - 3) * 1
    unit_width = 1.0 / total_units
    
    col_widths = []
    for col in col_labels:
        if col == 'Class':
            col_widths.append(1.5 * unit_width)
        elif col == 'n':
            col_widths.append(0.5 * unit_width)
        elif col == 'Bergen metrics':
            col_widths.append(1.5 * unit_width)
        else:
            col_widths.append(1.0 * unit_width)

    for col_idx, width in enumerate(col_widths):
        for row_idx in range(len(df) + 1):
            cell = tbl[(row_idx, col_idx)]
            cell.set_width(width)

    tbl.scale(1.2, 1.2)

    n_rows = len(df.values)
    n_cols = len(df.columns)

    for key, cell in tbl.get_celld().items():
        row, col = key
        cell.set_linewidth(0)

    for col in range(n_cols):
        tbl[(0, col)].set_linewidth(2)
        tbl[(0, col)].set_edgecolor('black')
        tbl[(0, col)].set_facecolor('#f2f2f2')
        tbl[(0, col)]._visible_edges = 'T'
    
    for col in range(n_cols):
        tbl[(1, col)].set_linewidth(2)
        tbl[(1, col)].set_edgecolor('black')
        tbl[(1, col)]._visible_edges = 'T'
    
    for col in range(n_cols):
        tbl[(n_rows, col)].set_linewidth(2)
        tbl[(n_rows, col)].set_edgecolor('black')
        tbl[(n_rows, col)]._visible_edges = 'B'

    weighted_col_idx = list(col_labels).index('Weighted')
    print(n_rows)
    plt.show()

summary_df_sorted = summary_df_sorted.drop('nMBE', axis=1)
plot_summary_table_final(summary_df_sorted, "Regression Summary Table (Final Version)")
