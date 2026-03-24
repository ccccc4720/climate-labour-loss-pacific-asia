import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde, linregress

stations_path = r"..\data\all_weather_stations_comprehensive.csv"
yearly_stats_path = r"..\data\yearly_statistics_2014_2023.csv"

stations_df = pd.read_csv(stations_path)
yearly_df = pd.read_csv(yearly_stats_path)

stations_df['LCZ_Type'] = np.where(
    stations_df['LCZ_Urban_total'] > 0.5, "Urban", "Natural Cover"
)

stations_df = stations_df[['Station', 'LCZ_Urban_total', 'LCZ_Type']].copy()

merged_df = yearly_df.merge(stations_df, left_on='City', right_on='Station', how='inner')
merged_df = merged_df[merged_df['data type'].isin(['Observation', 'ERA5-Land'])].copy()
merged_df['Loss fraction_sum'] = pd.to_numeric(merged_df['Loss fraction_sum'], errors='coerce')
merged_df['Year'] = pd.to_numeric(merged_df['Year'], errors='coerce')
merged_df = merged_df.dropna(subset=['Loss fraction_sum', 'Year'])

obs_df = merged_df[merged_df['data type'] == 'Observation'][['City', 'Year', 'Loss fraction_sum', 'LCZ_Type']]
era_df = merged_df[merged_df['data type'] == 'ERA5-Land'][['City', 'Year', 'Loss fraction_sum', 'LCZ_Type']]
regression_df = obs_df.merge(
    era_df, on=['City', 'Year', 'LCZ_Type'], suffixes=('_obs', '_era')
)

data_types = ['Observation', 'ERA5-Land']
lcz_types = ['Urban', 'Natural Cover']
climate_colors = {"Observation": "#ff9999", "ERA5-Land": "#66b3ff"}

sns.set_style("white")
plt.rcParams['font.size'] = 18
fig, axes = plt.subplots(2, 2, figsize=(12, 12), dpi=300, gridspec_kw={'width_ratios':[1,1], 'wspace':0.2, 'hspace':0.2})

for i, lcz_type in enumerate(lcz_types):
    ax_main = axes[i, 0]
    class_df = merged_df[merged_df['LCZ_Type'] == lcz_type]
    stats_df = class_df.groupby('data type')['Loss fraction_sum'].agg(['mean', 'std']).reindex(data_types)
    means = stats_df['mean'].values
    stds = stats_df['std'].values
    bar_width = 0.175
    bar_centers = [0.5 - bar_width/2, 0.5 + bar_width/2]
    bars = ax_main.bar(
        bar_centers, means, color=[climate_colors[k] for k in data_types],
        width=bar_width, alpha=0.7,
        yerr=stds, capsize=8, linewidth=2, error_kw=dict(lw=2, capthick=2)
    )
    ax_main.set_xticks(bar_centers)
    
    if i==1:
       ax_main.set_xticklabels(data_types, fontsize=18, rotation=45)
    else:
       ax_main.set_xticklabels([]) 
    
    ax_main.tick_params(axis='x', length=0, labelsize=18)
    ax_main.set_ylabel('Cumulative Loss Fraction\n[hr/person/yr]', fontsize=18)
    n_station = class_df['City'].nunique()
    ax_main.set_title(
        f'{lcz_type} ({n_station} stations)', fontsize=20, pad=10
    )
    for idx, bar in enumerate(bars):
        h = bar.get_height()
        if not np.isnan(h):
            offset = -45 if idx == 0 else 45
            ha = 'right' if idx == 0 else 'left'
            ax_main.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width()/2, h),
                ha=ha, va='center', fontsize=16, xytext=(offset, 0),
                textcoords='offset points', fontweight='bold')
    for j, dtype in enumerate(data_types):
        this = class_df[class_df['data type']==dtype]
        if len(this):
            ax_main.scatter(np.random.normal(bar_centers[j], 0.02, size=len(this)),
                           this['Loss fraction_sum'],
                           color='black', s=30, alpha=0.5, zorder=5)
    y_min, y_max = ax_main.get_ylim()
    start = np.floor(y_min / 100) * 100
    end = np.ceil(y_max / 100) * 100
    yticks = np.linspace(start, end, 3)
    ax_main.set_yticks(yticks)
    ax_main.set_yticklabels([f'{tick:.0f}' for tick in yticks], fontsize=18)
    ax_main.spines['left'].set_visible(True)
    ax_main.spines['left'].set_color('black')
    ax_main.spines['left'].set_linewidth(2)
    ax_main.spines['bottom'].set_visible(True)
    ax_main.spines['bottom'].set_color('black')
    ax_main.spines['bottom'].set_linewidth(2)
    ax_main.tick_params(axis='y', which='both', color='black', width=2, length=14, 
                        left=True, right=False, direction='out', labelsize=18)
    ax_main.tick_params(axis='x', which='both', color='black', width=2, length=8, 
                        bottom=True, top=False, direction='out', labelsize=18)
    y_range = np.linspace(y_min, y_max, 100) if y_max > y_min else np.linspace(0, 1, 100)
    dist_width_factor = 0.1
    dist_offset = 0.05
    obs = class_df[class_df['data type']=='Observation']['Loss fraction_sum']
    if len(obs) > 1:
        try:
            kde = gaussian_kde(obs)
            kde_vals = kde(y_range) / max(kde(y_range)) * dist_width_factor
            ax_main.fill_betweenx(y_range,
                bar_centers[0] - bar_width/2 - dist_offset - kde_vals,
                bar_centers[0] - bar_width/2 - dist_offset,
                color=climate_colors['Observation'], alpha=0.3)
        except Exception:
            pass
    era = class_df[class_df['data type']=='ERA5-Land']['Loss fraction_sum']
    if len(era) > 1:
        try:
            kde = gaussian_kde(era)
            kde_vals = kde(y_range) / max(kde(y_range)) * dist_width_factor
            ax_main.fill_betweenx(y_range,
                bar_centers[1] + bar_width/2 + dist_offset,
                bar_centers[1] + bar_width/2 + dist_offset + kde_vals,
                color=climate_colors['ERA5-Land'], alpha=0.3)
        except Exception:
            pass
    ax_main.set_xlim(0, 1)
    ax_main.spines[['top', 'right']].set_visible(False)
    ax_main.grid(False)

    ax = axes[i, 1]
    reg_data = regression_df[regression_df['LCZ_Type'] == lcz_type]
    if len(reg_data) >= 2:
        x = reg_data['Loss fraction_sum_obs']
        y = reg_data['Loss fraction_sum_era']
        xy_min = min(x.min(), y.min())
        xy_max = max(x.max(), y.max())
        margin = (xy_max - xy_min) * 0.07
        xy_min -= margin
        xy_max += margin
        ax.scatter(x, y, color='#8c8c8c', alpha=0.5, label='Station-Year Data', s=30)
        slope, intercept, r_value, p_value, std_err = linregress(x, y)
        x_line = np.array([xy_min, xy_max])
        y_line = slope * x_line + intercept
        ax.plot(x_line, y_line, color='k', lw=3, label='Regression')
        eq = f'y = {slope:.2f}x + {intercept:.2f}\n$R^2$ = {r_value**2:.2f}\nn = {round(len(y))}'
        ax.text(0.05, 0.95, eq, transform=ax.transAxes, fontsize=16,
                verticalalignment='top', bbox=dict(facecolor='white', alpha=0.85, edgecolor='gray'))

        ax.set_xlim(max(0,xy_min), xy_max)
        ax.set_ylim(max(0,xy_min), xy_max)
        ax.set_aspect('equal', adjustable='box')
        ax.plot([max(0,xy_min), xy_max], [max(0,xy_min), xy_max], '--', color='gray', lw=2, alpha=0.6, zorder=1)
        xticks = np.linspace(xy_min, xy_max, 3)        
        yticks = np.linspace(xy_min, xy_max, 3)
        
        start = max(0,np.floor(xy_min / 100) * 100)
        end = np.ceil(xy_max / 100) * 100
        xticks = np.linspace(start, end, 3)
        yticks = np.linspace(start, end, 3)
        
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t:.0f}" for t in xticks], fontsize=16)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{t:.0f}" for t in yticks], fontsize=16)
        ax.spines['bottom'].set_visible(True)
        ax.spines['bottom'].set_color('black')
        ax.spines['bottom'].set_linewidth(2)
        ax.spines['left'].set_visible(True)
        ax.spines['left'].set_color('black')
        ax.spines['left'].set_linewidth(2)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(axis='y', which='both', color='black', width=2, length=14, left=True, right=False, direction='out', labelsize=16)
        ax.tick_params(axis='x', which='both', color='black', width=2, length=8, bottom=True, top=False, direction='out', labelsize=16)
        ax.set_xlabel('Observation [hr/person/yr]', fontsize=18)
        ax.set_ylabel('ERA5-Land [hr/person/yr]', fontsize=18)
    else:
        ax.text(0.5, 0.5, 'Insufficient data', ha='center', va='center', fontsize=16)
        ax.set_title(f'Regression: {lcz_type}', fontsize=20)
        for spine in ['bottom','right']:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_color('black')
            ax.spines[spine].set_linewidth(2)
        ax.spines['top'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])

handles = [
    plt.Rectangle((0,0),1,1, color=climate_colors['Observation'], alpha=0.7, label='Observation'),
    plt.Rectangle((0,0),1,1, color=climate_colors['ERA5-Land'], alpha=0.7, label='ERA5-Land'),
    plt.Line2D([], [], color='black', marker='o', markersize=8, linestyle='None', label='Yearly Cumulative Loss Fraction')
]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.97), ncol=3, frameon=False, fontsize=18)
fig.suptitle('(b) Cumulative Loss Fraction Comparison & Regression by Urbanicity', fontsize=23, y=1, weight='bold')
plt.tight_layout()
plt.show()
