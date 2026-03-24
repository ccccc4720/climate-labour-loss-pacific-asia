import rasterio
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
import pandas as pd
from scipy.ndimage import binary_dilation
from matplotlib.font_manager import FontProperties

koppen_classes = {
    1: ("Af", [0, 0, 255]),
    2: ("Am", [0, 120, 255]),
    3: ("Aw", [70, 170, 250]),
    4: ("BWh", [255, 0, 0]),
    5: ("BWk", [255, 150, 150]),
    6: ("BSh", [245, 165, 0]),
    7: ("BSk", [255, 220, 100]),
    8: ("Csa", [255, 255, 0]),
    9: ("Csb", [200, 200, 0]),
    10: ("Csc", [150, 150, 0]),
    11: ("Cwa", [150, 255, 150]),
    12: ("Cwb", [100, 200, 100]),
    13: ("Cwc", [50, 150, 50]),
    14: ("Cfa", [200, 255, 80]),
    15: ("Cfb", [100, 255, 80]),
    16: ("Cfc", [50, 200, 0]),
    17: ("Dsa", [255, 0, 255]),
    18: ("Dsb", [200, 0, 200]),
    19: ("Dsc", [150, 50, 150]),
    20: ("Dsd", [150, 100, 150]),
    21: ("Dwa", [170, 175, 255]),
    22: ("Dwb", [90, 120, 220]),
    23: ("Dwc", [75, 80, 180]),
    24: ("Dwd", [50, 0, 135]),
    25: ("Dfa", [0, 255, 255]),
    26: ("Dfb", [55, 200, 255]),
    27: ("Dfc", [0, 125, 125]),
    28: ("Dfd", [0, 70, 95]),
    29: ("ET", [178, 178, 178]),
    30: ("EF", [102, 102, 102]),
}

koppen_tif = r"..\data\koppen_geiger_tif\1991_2020\koppen_geiger_0p1.tif"
station_summary_csv = r"..\data\station_summary_statistics.csv"

try:
    station_summary_full = pd.read_csv(station_summary_csv)
    station_summary = station_summary_full[station_summary_full['data type'] == 'Observation'].copy()
    print("Station summary data loaded and filtered for 'Observation' type.")
except FileNotFoundError:
    print(f"Warning: Could not find {station_summary_csv}")
    station_summary = pd.DataFrame({
        'City': ['Keelung', 'Hsinchu', 'Osaka'],
        'lat': [25.13330, 24.82790, 34.68250],
        'lon': [121.74050, 121.01420, 135.51920],
        'data type': ['Observation', 'Observation', 'Observation'],
        'Wet Bulb Globe Temperature_mean': [28.5, 27.8, 26.5],
        'Wet Bulb Globe Temperature_std': [0.5, 0.4, 0.3]
    })

if not station_summary.empty:
    std_values = station_summary['Wet Bulb Globe Temperature_std'].values
    std_min = std_values.min()
    std_mean = std_values.mean()
    std_max = std_values.max()
    print(f"Std statistics: Min={std_min:.3f}, Mean={std_mean:.3f}, Max={std_max:.3f}")
else:
    std_min, std_mean, std_max = 0.3, 0.5, 0.7

fig, ax = plt.subplots(figsize=(6, 8), dpi=600)

try:
    buffer_deg = 1
    with rasterio.open(koppen_tif) as src:
        all_lons = station_summary['lon'].values
        all_lats = station_summary['lat'].values
        min_lon, max_lon = all_lons.min() - buffer_deg, all_lons.max() + buffer_deg
        min_lat, max_lat = all_lats.min() - buffer_deg, all_lats.max() + buffer_deg
        
        row_min, col_min = src.index(min_lon, max_lat)
        row_max, col_max = src.index(max_lon, min_lat)
        
        row_start, row_stop = min(row_min, row_max), max(row_min, row_max)
        col_start, col_stop = min(col_min, col_max), max(col_min, col_max)
        
        window = rasterio.windows.Window(col_start, row_start, col_stop - col_start, row_stop - row_start)
        kg_data = src.read(1, window=window)
        kg_data[kg_data == src.nodata] = 0
        
        left, top = src.xy(row_start, col_start)
        right, bottom = src.xy(row_stop, col_stop)
        extent = [left, right, bottom, top]
        
        xticks = np.arange(left + 0.25+2, right, 5)
        yticks = np.arange(bottom - 0.35, top, 5)

        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        
        land_mask = kg_data > 0
        dilated_land = binary_dilation(land_mask)
        coastline_mask = dilated_land & ~land_mask
        coastline_code = max(koppen_classes.keys()) + 1
        kg_data[coastline_mask] = coastline_code

        max_class = max(koppen_classes.keys())
        color_list = np.zeros((max_class + 2, 3), dtype=np.uint8)
        color_list[0] = [194, 235, 237]
        for k, (label, rgb) in koppen_classes.items():
            color_list[k] = rgb
        color_list[coastline_code] = [0, 0, 0]

        cmap = ListedColormap(color_list / 255.0)
        im = ax.imshow(kg_data, cmap=cmap, extent=extent, origin="upper", interpolation="nearest")
        
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        
except FileNotFoundError:
    print("Warning: Koppen raster file not found, using simplified background")
    ax.set_xlim(120, 140)
    ax.set_ylim(22, 38)
    ax.set_facecolor('lightblue')
    kg_data = np.array([[1, 2], [3, 4]])

if not station_summary.empty:
    colors = station_summary['Wet Bulb Globe Temperature_mean'].values
    sizes = station_summary['Wet Bulb Globe Temperature_std'].values * 10

    ax.scatter(station_summary['lon'], station_summary['lat'],
               c=colors, s=sizes,
               cmap='Reds', marker='o',
               alpha=0.9, edgecolors='black', linewidth=0.5,
               label='Observation Stations', zorder=5)

try:
    unique_classes = np.unique(kg_data)
    legend_elements = []
    if 0 in unique_classes:
        legend_elements.append(Patch(facecolor='#c2ebed', edgecolor='w', label="Ocean"))
    if 'coastline_code' in locals() and coastline_code in unique_classes:
        legend_elements.append(Patch(facecolor='black', edgecolor='w', label="Coastline"))

    for k in sorted(unique_classes):
        if k in koppen_classes:
            legend_elements.append(Patch(facecolor=np.array(koppen_classes[k][1])/255,
                                        edgecolor='w',
                                        label=f"{koppen_classes[k][0]}"))

    num_cols = 9
    num_rows = 2
    legend = fig.legend(handles=legend_elements,
               loc='upper center',
               bbox_to_anchor=(0.5, 0.95),
               ncol=num_cols,
               fontsize=9, 
               title="(a) Koppen-Geiger Climate Map with Studied MSS",
               title_fontsize=14,
               framealpha=0.93,
               columnspacing=0.5,
               handletextpad=0.2,
               handlelength=0.6,
               borderpad=0.5,
               frameon=False,
               borderaxespad=0.3)
    legend.get_title().set_fontweight('bold')
except Exception as e:
    print(f"Warning: Could not create Koppen legend. Error: {e}")

if not station_summary.empty:
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    koppen_legend_height = len(legend_elements) * 0.025
    colorbar_y_position = -0.5
    mappable = plt.cm.ScalarMappable(cmap='Reds')
    mappable.set_array(station_summary['Wet Bulb Globe Temperature_mean'])
    cbaxes = inset_axes(ax, width="20%", height="3%",
                       bbox_to_anchor=(0, colorbar_y_position, 1, 1),
                       bbox_transform=ax.transAxes)
    cbaxes.set_facecolor('white')
    cbaxes.patch.set_alpha(1.0)
    cbar = plt.colorbar(mappable, cax=cbaxes, orientation='horizontal')
    cbar.set_label('WBGT Mean (°C)', fontsize=8, fontweight='bold')
    cbar.ax.tick_params(labelsize=7)

if not station_summary.empty:
    scatter_legend_y_position = colorbar_y_position - 0.05
    size_legend_ax = inset_axes(ax, width="20%", height="20%",
                               bbox_to_anchor=(0, scatter_legend_y_position, 1, 1),
                               bbox_transform=ax.transAxes)
    size_legend_ax.set_facecolor('white')
    size_legend_ax.patch.set_alpha(1.0)
    size_legend_ax.set_xlim(0, 1)
    size_legend_ax.set_ylim(0, 1)
    size_legend_ax.axis('off')
    size_ref_values = [std_min, std_mean, std_max]
    print(size_ref_values)
    size_ref_labels = ['Min', 'Mean', 'Max']
    size_ref_sizes = [val * 10 for val in size_ref_values]
    print(size_ref_sizes)
    positions = [0.2, 0.5, 0.8]
    for i, (val, label, size, pos) in enumerate(zip(size_ref_values, size_ref_labels, size_ref_sizes, positions)):
        radius = np.sqrt(size/np.pi)/100
        circle = plt.Circle((pos, 0.6), radius,
                            color='red', alpha=0.7,
                            edgecolor='black', linewidth=0.5)
        size_legend_ax.add_patch(circle)
        size_legend_ax.text(pos, 0.45, f'{val:.2f}',
                            ha='center', va='center', fontsize=7, fontweight='bold')
    size_legend_ax.text(0.5, 0.35, 'WBGT Std (°C)',
                        ha='center', va='center', fontsize=8, fontweight='bold')

ax.set_xlabel('Longitude', fontsize=11)
ax.set_ylabel('Latitude', fontsize=11)
ax.grid(True, alpha=0.3)
for label in (ax.get_xticklabels() + ax.get_yticklabels()):
    label.set_fontsize(11)
plt.tight_layout()
plt.show()

print("\n=== Observation Station Summary ===")
if not station_summary.empty:
    print(f"Total Observation stations: {len(station_summary)}")
    print(f"Temperature range: {station_summary['Wet Bulb Globe Temperature_mean'].min():.1f} - {station_summary['Wet Bulb Globe Temperature_mean'].max():.1f}°C")
    print(f"Temperature std range: {station_summary['Wet Bulb Globe Temperature_std'].min():.3f} - {station_summary['Wet Bulb Globe Temperature_std'].max():.3f}°C")
else:
    print("No 'Observation' data found to display.")
