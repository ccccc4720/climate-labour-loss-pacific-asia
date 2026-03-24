import rasterio
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
import pandas as pd
from scipy.ndimage import binary_dilation

lcz_colors = [
    '#910613', '#D9081C', '#FF0A22', '#C54F1E', '#FF6628', '#FF985E',
    '#FDED3F', '#BBBBBB', '#FFCBAB', '#565656', '#006A18', '#00A926',
    '#628432', '#B5DA7F', '#000000', '#FCF7B1', '#656BFA', '#c2ebed'
]

lcz_labels = [
    'Compact high-rise',
    'Compact mid-rise',
    'Compact low-rise',
    'Open high-rise',
    'Open mid-rise',
    'Open low-rise',
    'Light low-rise',
    'Large low-rise',
    'Sparsely built',
    'Heavy industry',
    'Dense trees',
    'Scattered trees',
    'Scrub',
    'Low plants',
    'Bare paved',
    'Bare soil',
    'Water',
    'Ocean'
]

lcz_tif = r'..\data\lcz_v3.tif'
station_summary_csv = r"..\data\station_summary_statistics.csv"
stations_comprehensive_csv = r"..\data\all_weather_stations_comprehensive.csv"

stations = pd.read_csv(stations_comprehensive_csv)

try:
    station_summary_full = pd.read_csv(station_summary_csv)
    station_summary = station_summary_full[station_summary_full['data type'] == 'Observation'].copy()
    print("Station summary data loaded and filtered for 'Observation' type.")
except FileNotFoundError:
    print(f"Warning: Could not find {station_summary_csv}")
    station_summary = pd.DataFrame()

enriched = station_summary.merge(stations[['Station', 'LCZ_Urban_total', 'Height_m']], how='left', left_on='City', right_on='Station')

enriched = enriched.dropna(subset=['LCZ_Urban_total', 'Height_m', 'lon', 'lat'])

fig, ax = plt.subplots(figsize=(6, 8), dpi=600)

try:
    buffer_deg = 1
    all_lons = enriched['lon'].values
    all_lats = enriched['lat'].values
    with rasterio.open(lcz_tif) as src:
        min_lon, max_lon = all_lons.min() - buffer_deg, all_lons.max() + buffer_deg
        min_lat, max_lat = all_lats.min() - buffer_deg, all_lats.max() + buffer_deg
        row_min, col_min = src.index(min_lon, max_lat)
        row_max, col_max = src.index(max_lon, min_lat)
        row_start, row_stop = min(row_min, row_max), max(row_min, row_max)
        col_start, col_stop = min(col_min, col_max), max(col_min, col_max)
        window = rasterio.windows.Window(col_start, row_start, col_stop - col_start, row_stop - row_start)
        lcz_data = src.read(1, window=window)
        lcz_data[lcz_data == src.nodata] = 17
        left, top = src.xy(row_start, col_start)
        right, bottom = src.xy(row_stop, col_stop)
        extent = [left, right, bottom, top]
        cmap = ListedColormap(lcz_colors)
        ax.imshow(lcz_data, cmap=cmap, extent=extent, origin="upper", interpolation="nearest")
except Exception:
    print("Warning: LCZ raster file not found, using simplified background")
    ax.set_xlim(120, 140)
    ax.set_ylim(22, 38)
    ax.set_facecolor('lightblue')

if not enriched.empty:
    norm_urban = enriched['LCZ_Urban_total']
    scatter_c = norm_urban
    sizes = np.sqrt(enriched['Height_m'].clip(lower=1)) * 7.5

    sc = ax.scatter(
        enriched['lon'], enriched['lat'],
        c=scatter_c, cmap='Greys', s=sizes,
        marker='o', alpha=0.95, edgecolors='black', linewidth=0.7, zorder=5
    )

try:
    unique_classes = np.linspace(0,17,18)
    legend_elements = []
    for code in sorted(unique_classes):
        if int(code) >= 0 and int(code) < len(lcz_labels):
            legend_elements.append(
                Patch(facecolor=lcz_colors[int(code)],
                      edgecolor='w',
                      label=f"{lcz_labels[int(code)]}")
            )

    num_cols = 6
    legend = fig.legend(handles=legend_elements,
                        loc='upper center',
                        bbox_to_anchor=(0.55, 0.97),
                        ncol=num_cols,
                        fontsize=9,
                        title="(a) Land Cover Map with Studied MSS",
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
    print(f"Warning: Could not create LCZ legend. Error: {e}")

if not enriched.empty:
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    colorbar_y_position = -0.5
    colorbar_ax = inset_axes(ax, width="20%", height="3%",
                             bbox_to_anchor=(0, colorbar_y_position, 1, 1),
                             bbox_transform=ax.transAxes)
    colorbar_ax.patch.set_alpha(1.0)
    from matplotlib.cm import ScalarMappable
    import matplotlib.colors as mcolors
    norm = mcolors.Normalize(vmin=enriched['LCZ_Urban_total'].min(), vmax=enriched['LCZ_Urban_total'].max())
    cbar = plt.colorbar(ScalarMappable(norm=norm, cmap="Greys"),
                        cax=colorbar_ax, orientation='horizontal')
    cbar.set_label('Urbanicity', fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    scatter_legend_y_position = colorbar_y_position - 0.05
    size_ax = inset_axes(ax, width="20%", height="20%",
                               bbox_to_anchor=(0, scatter_legend_y_position, 1, 1),
                               bbox_transform=ax.transAxes)
    
    size_ax.set_facecolor('white')
    size_ax.patch.set_alpha(1.0)
    size_ax.set_xlim(0, 1)
    size_ax.set_ylim(0, 1)
    size_ax.axis('off')

    rvals = [enriched['Height_m'].min(), enriched['Height_m'].mean(), enriched['Height_m'].max()]
    rsizes = [np.sqrt(r) for r in rvals]
    size_ref_labels = ['Min', 'Mean', 'Max']
    size_ref_values = [np.sqrt(r)*7.5 for r in rvals]
    size_ref_sizes = [val for val in size_ref_values]
    positions = [0.2, 0.5, 0.8]
    for i, (val, label, size, pos) in enumerate(zip(rvals, size_ref_labels, size_ref_sizes, positions)):
        radius = np.sqrt(size/np.pi)/100
        circle = plt.Circle((pos, 0.6), radius,
                            color='gray', alpha=0.7,
                            edgecolor='black', linewidth=0.5)
        size_ax.add_patch(circle)
        size_ax.text(pos, 0.45, f'{val:.0f}',
                            ha='center', va='center', fontsize=7)
    size_ax.text(0.5, 0.35, 'Height (m)',
                        ha='center', va='center', fontsize=8)

ax.set_xlabel('Longitude', fontsize=11)
ax.set_ylabel('Latitude', fontsize=11)
ax.grid(True, alpha=0.3)
for label in (ax.get_xticklabels() + ax.get_yticklabels()):
    label.set_fontsize(11)
    
plt.tight_layout()
plt.show()
