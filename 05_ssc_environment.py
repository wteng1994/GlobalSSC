from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from pyproj import Geod


def xyz(lon, lat):
    x, y = np.deg2rad(lon), np.deg2rad(lat)
    return np.c_[np.cos(y)*np.cos(x), np.cos(y)*np.sin(x), np.sin(y)]


def nearby(lon, lat, x, y):
    tree = cKDTree(xyz(x, y))
    geod = Geod(ellps="WGS84")
    chord = 2*np.sin(50000*1.008/(2*6371000))
    rows, cells = [], []
    for i in range(0, len(lon), 8192):
        hits = tree.query_ball_point(xyz(lon[i:i+8192], lat[i:i+8192]), chord)
        count = np.fromiter(map(len, hits), dtype=int)
        if count.sum() == 0:
            continue
        r = np.repeat(i + np.arange(len(count)), count)
        c = np.concatenate([h for h in hits if h])
        ok = geod.inv(lon[r], lat[r], x[c], y[c])[2] <= 50000 + 1e-6
        rows.append(r[ok])
        cells.append(c[ok])
    r, c = np.concatenate(rows), np.concatenate(cells)
    ids, col = np.unique(c, return_inverse=True)
    return csr_matrix((np.ones(len(r)), (r, col)), shape=(len(lon), len(ids))), ids


def radius_mean(matrix, values):
    valid = np.isfinite(values)
    counts = matrix @ valid.astype(float)
    return np.divide(matrix @ np.where(valid, values, 0), counts,
                     out=np.full(counts.shape, np.nan), where=counts > 0)


def era5_means(points, grid):
    fields = ["wave_height_m", "swell_height_m", "wind_wave_height_m", "wave_period_s",
              "sst_k", "precipitation_m"]
    x, y = np.meshgrid(grid["longitude"][:], grid["latitude"][:])
    values = np.column_stack([grid[name][:].ravel() for name in fields])
    valid = np.isfinite(values).any(axis=1)
    matrix, ids = nearby(*points.T, x.ravel()[valid], y.ravel()[valid])
    return radius_mean(matrix, values[valid][ids])


def sea_level_trend(quarterly):
    dates = np.array([f"{year}-{month:02d}-15" for year in range(2000, 2020)
                      for month in (1, 4, 7, 10)], dtype="datetime64[D]")
    years = (dates - dates[0]).astype(float) / 365.2425
    q = quarterly.T
    good = np.isfinite(q)
    span = np.where(good, years[:, None], -np.inf).max(0) - np.where(good, years[:, None], np.inf).min(0)
    keep = ((good.sum(0) >= 40) & (good.reshape(20, 4, -1).sum(0).min(0) >= 8) &
            (good[:20].sum(0) >= 8) & (good[-20:].sum(0) >= 8) & (span >= 15))
    i, j = np.triu_indices(80, 1)
    same = i % 4 == j % 4
    i, j = i[same], j[same]
    trend = np.full(len(quarterly), np.nan)
    for start in range(0, len(quarterly), 512):
        ix = start + np.flatnonzero(keep[start:start+512])
        obs = q[:, ix]
        trend[ix] = np.nanmedian((obs[j] - obs[i]) / (years[j] - years[i])[:, None], axis=0)
    return trend


ROOT = Path(__file__).resolve().parent
SETTINGS = ('All', 'Muddy', 'Sandy', 'Rocky')
MARKERS = {'Muddy': 'D', 'Sandy': '^', 'Rocky': 'o', 'Other': 's'}
COLORS = {'Muddy': '#634635', 'Sandy': '#ad7c3d', 'Rocky': '#d5c976'}
LOG_DRIVERS = {'river_outflow_density', 'population'}
SHADING = {
    'All': ('#e3f2fb', '#a0cae5'), 'Muddy': ('#e0d7d0', '#b19f94'),
    'Sandy': ('#efe6d7', '#d8c0a1'), 'Rocky': ('#f7f6e7', '#ece8c3'),
}

AXES = {
    'wave_height': ('Significant wave height (m)', (.1056, 3.861), [.0232, 3.924], [1, 2, 3], [1, 2, 3]),
    'swell_height': ('Significant height of swell (m)', (.104, 2.908), (.0672, 2.985), [.5, 1, 1.5, 2, 2.5], [1, 2]),
    'wind_wave_height': ('Significant height of wind waves (m)', (-.03475, 2.2124), (-.0786, 2.3401), [0, .5, 1, 1.5, 2], [0, .5, 1, 1.5, 2]),
    'wave_period': ('Mean wave period (s)', (2.485, 11.127), (2.317, 11.365), [4, 6, 8, 10], [4, 6, 8, 10]),
    'tidal_range': ('Tidal range (m)', (-.294, 12.64), (-.657, 13.133), list(range(0, 13, 2)), [0, 5, 10]),
    'river_outflow_density': ('River outflow index', (.01837, 1.565e9), (.006765, 4.091e8), [1, 100, 1e4, 1e6, 1e8], [1, 1e3, 1e6]),
    'sea_level_trend': ('Sea level trend (mm yr$^{-1}$)', (-3.124, 8.358), (-3.827, 9.189), [-2.5, 0, 2.5, 5, 7.5], [0, 5]),
    'sea_temperature': ('Sea-surface temperature (K)', (270.913, 305.008), (270.591, 305.33), list(range(275, 306, 5)), [280, 290, 300]),
    'precipitation': ('Total precipitation (m)', (-.000821, .028874), (-.002225, .041933), [0, .005, .01, .015, .02, .025], [0, .01, .02, .03, .04]),
    'gdp': ('GDP (USD)', (-1523, 88652), (-3212, 96654), list(range(0, 80001, 20000)), list(range(0, 80001, 20000))),
    'population': ('Population', (.11793, 331411), (.06045, 423804), [1, 10, 100, 1000, 10000, 100000], [1, 100, 10000]),
}
DIAMETERS = {
    'wave_height': ((5, 9.08), (6.55, 11.23), (4.63, 12.5)),
    'swell_height': ((5.69, 12.58), (4.58, 11.41), (4.59, 11.5)),
    'wind_wave_height': ((5.07, 14.59), (5.43, 8.40), (5.12, 10.89)),
    'wave_period': ((4.83, 8.38), (5, 10.11), (4.17, 10.14)),
    'tidal_range': ((3.82, 19.11), (2.70, 13.52), (2.70, 13.52)),
    'river_outflow_density': ((7.44, 15.68), (7.53, 17.27), (6.96, 17.27)),
    'sea_level_trend': ((6.70, 17.63), (5.38, 10.09), (2.70, 11)),
    'sea_temperature': ((4.61, 8.14), (8.31, 12.82), (4.42, 11.14)),
    'precipitation': ((7.27, 12.48), (4.72, 7.48), (2.70, 11.85)),
    'gdp': ((3.79, 18.97), (2.68, 13.41), (2.68, 13.41)),
    'population': ((3.79, 18.96), (2.68, 13.41), (2.68, 13.41)),
}
COLOR_TICKS = [
    (.09, .451, .812), (.157, .485, .814), (.04, .371, .701), (.089, .449, .809),
    (.221, .607, .993), (.252, .598, .944), (.134, .444, .754), (.104, .448, .792),
    (.081, .473, .865), (.246, .613, .981), (.037, .357, .676, .996),
]


def predictors():
    columns = ['longitude', 'latitude', 'geomorphic_setting', 'ssc_mg_l', 'footprint_id',
               'coastal_slope', 'wave_height_m', 'river_outflow_density', 'population',
               'bs_copdem', 'tidal_range_m', 'gdp_ppp_usd2017_2015']
    data = pd.read_csv(ROOT / 'data/long_term_ssc.csv', usecols=columns, float_precision='round_trip')
    data = data.rename(columns={'bs_copdem': 'backshore_slope', 'tidal_range_m': 'tidal_range',
                                'gdp_ppp_usd2017_2015': 'gdp', 'wave_height_m': 'mean_wave_height_m'})
    coords, index = np.unique(data[['longitude', 'latitude']].to_numpy(), axis=0, return_inverse=True)
    with Dataset(ROOT / 'data/environment.nc') as ds:
        ds.set_auto_mask(False)
        data[['wave_height', 'swell_height', 'wind_wave_height', 'wave_period',
              'sea_temperature', 'precipitation']] = era5_means(coords, ds['era5'])[index]
        data['sea_level_trend'] = sea_level_trend(ds['sea_level/sla_mm'][:])[data.footprint_id]
    return data


def binned_ssc(data, driver, by_setting):
    count, minimum = (40, 5) if by_setting else (60, 100)
    symbol = 'backshore_slope' if driver in ('gdp', 'population', 'tidal_range',
                                             'river_outflow_density') else 'coastal_slope'
    if by_setting and driver == 'river_outflow_density':
        symbol = 'mean_wave_height_m'
    cols = [driver, 'ssc_mg_l', 'geomorphic_setting', symbol]
    d = data[cols].dropna(subset=cols if by_setting else cols[:2])
    x = d[driver]
    if driver in LOG_DRIVERS:
        d = d.loc[x > 0]
        x = np.log10(d[driver])
    edges = np.linspace(x.min(), x.max(), count + 1)
    centres = (edges[1:] + edges[:-1]) / 2
    if driver in LOG_DRIVERS:
        centres = 10**centres
    d = d.assign(bin=np.digitize(x, edges) - 1)
    d = d.loc[d.bin < count]
    known = d.geomorphic_setting.isin(SETTINGS[1:])
    if by_setting:
        d = d.loc[known]
    else:
        counts = d[known].groupby(['bin', 'geomorphic_setting']).size().unstack(fill_value=0)
    groups = d.groupby(['geomorphic_setting', 'bin'] if by_setting else 'bin')
    result = groups.ssc_mg_l.quantile([.1, .25, .5, .75, .9]).unstack()
    result.columns = ['ssc_p10', 'ssc_p25', 'ssc_median', 'ssc_p75', 'ssc_p90']
    result['segments'] = groups.size()
    result['symbol_median'] = groups[symbol].median()
    result['symbol_variable'] = symbol
    if not by_setting:
        result['dominant_setting'] = counts.idxmax(axis=1).reindex(result.index, fill_value='Other')
    result = result[result.segments >= minimum].reset_index()
    result['setting'] = result.geomorphic_setting if by_setting else 'All'
    result['driver'] = driver
    result['bin_center'] = centres[result.bin]
    return result


def draw_global(fig, ax, data, driver, row, scale):
    values = data.symbol_median
    norm = Normalize(*np.percentile(values, [5, 95]), clip=True)
    for setting, group in data.groupby('dominant_setting'):
        ax.scatter(group.bin_center, group.ssc_median, c=group.symbol_median, norm=norm,
                   cmap='Blues', marker=MARKERS[setting], s=80 * scale**2,
                   edgecolor='black', linewidth=.40, zorder=3)
    handles = [Patch(facecolor=c, edgecolor='none') for c in SHADING['All']]
    ax.legend(handles, ['P10–P90', 'P25–P75 (IQR)'], loc='upper left', frameon=False,
              fontsize=7.4, handlelength=1.5, labelspacing=.15, borderpad=.14)
    left, bottom = .80, .74
    if row == 0:
        left, bottom = .76, .65 if driver == 'wave_height' else .69
    if driver == 'river_outflow_density':
        left, bottom = .81, .05
    bar = ax.inset_axes([left, bottom, .068, .22])
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm, 'Blues'), cax=bar)
    fractions = COLOR_TICKS[list(AXES).index(driver)]
    ticks = norm.vmin + np.array(fractions) * (norm.vmax - norm.vmin)
    cbar.set_ticks(ticks, labels=[f'{v:.2f}' for v in ticks])
    bar.tick_params(direction='in', length=1.7, width=.35, labelsize=7, pad=.8)
    cbar.outline.set_linewidth(.35)
    if row == 0:
        bar.set_title('Coastal slope', fontsize=7.3, pad=1.4)


def draw_setting(ax, data, driver, setting, col, row, pool, scale):
    values = data.symbol_median.to_numpy()
    role = data.symbol_variable.iloc[0]
    if role == 'coastal_slope':
        low, high = np.percentile(values, [10, 90])
    else:
        low, high = values.min(), values.max()
    widths = np.array(DIAMETERS[driver][col-1]) * scale
    if setting == 'Muddy':
        widths /= np.sqrt(2)

    def areas(x):
        f = (x - low) / (high - low)
        if role == 'coastal_slope':
            f = np.clip(f, 0, 1)
        return widths[0]**2 + f * (widths[1]**2 - widths[0]**2)

    marker = MARKERS[setting]
    ax.scatter(data.bin_center, data.ssc_median, s=areas(values), marker=marker,
               facecolor=COLORS[setting], edgecolor='black', linewidth=.52, zorder=3)
    values_for_key = pool.symbol_median if role == 'mean_wave_height_m' else values
    quantiles = np.percentile(values_for_key, [10, 50, 90])
    handles = [ax.scatter([], [], s=s, marker=marker, facecolor='none', edgecolor='black',
                          linewidth=.49) for s in areas(quantiles)]
    labels = [f'{v:.2g}' if driver == 'sea_level_trend' else f'{v:.2f}' for v in quantiles]
    loc, title = 'upper left', None
    if row == 0 and col == 1:
        loc, title = 'lower left', 'Coastal slope'
    if driver == 'river_outflow_density' and col == 1:
        loc, title = 'lower left', 'Wave height (m)'
    leg = ax.legend(handles, labels, title=title, frameon=False, loc=loc,
                    fontsize=6.4, title_fontsize=7.3, handletextpad=.20,
                    handlelength=1, labelspacing=.04, borderpad=.10, borderaxespad=.20)
    if title:
        leg.get_title().set_ha('left')
        leg.set_alignment('left')
    if row == 0:
        ed6 = driver == 'sea_level_trend'
        ax.text(.044 if ed6 else .965, .025 if ed6 else .965, f'{setting} coast',
                transform=ax.transAxes, ha='left' if ed6 else 'right',
                va='bottom' if ed6 else 'top', fontsize=7.8, color=COLORS[setting])
        if ed6 and col == 1:
            leg.set_bbox_to_anchor((0, .075))


def plot(data, drivers, outfile):
    n = len(drivers)
    fig = plt.figure(figsize=(7.6, 7.6 * (1.676 if n == 6 else 1.392)))
    grid = fig.add_gridspec(n, 4, width_ratios=[1.19, 1, 1, 1],
                            top=.987, bottom=.026, left=.046, right=.997,
                            hspace=.215, wspace=.048)
    scale = fig.get_figwidth() * 72 / 1220
    for row, driver in enumerate(drivers):
        part = data[data.driver == driver]
        pool = part[part.setting != 'All']
        label, global_lim, class_lim, global_ticks, class_ticks = AXES[driver]
        for col, setting in enumerate(SETTINGS):
            ax = fig.add_subplot(grid[row, col])
            group = part[part.setting == setting]
            x = group.bin_center
            for lo, hi, color in zip(['ssc_p10', 'ssc_p25'], ['ssc_p90', 'ssc_p75'], SHADING[setting]):
                ax.fill_between(x, group[lo], group[hi], step='mid', color=color,
                                edgecolor='none')
            ax.set_yscale('log')
            ax.set_ylim(2, 280)
            ax.set_yticks([10, 100], labels=['10', '100'])
            ax.tick_params(which='both', direction='in', right=True, top=True,
                           labelleft=col == 0, pad=1.5)
            ax.tick_params(which='major', length=3, width=.55)
            ax.tick_params(which='minor', length=1.6, width=.45)
            if driver in LOG_DRIVERS:
                ax.set_xscale('log')
                ax.xaxis.set_major_formatter(FuncFormatter(
                    lambda v, pos: f'{v/1e6:g}M' if v >= 1e6 else f'{v/1e3:g}k' if v >= 1e3 else f'{v:g}'))
            else:
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f'{v:g}'))
            ax.set_xlim(class_lim if col else global_lim)
            ax.set_xticks(class_ticks if col else global_ticks)
            ax.text(0, 1.014, chr(97 + row * 4 + col), transform=ax.transAxes,
                    ha='left', va='bottom', fontweight='bold', fontsize=8.8)
            if col:
                draw_setting(ax, group, driver, setting, col, row, pool, scale)
            else:
                ax.set_ylabel('SSC (mg L$^{-1}$)', labelpad=.9)
                draw_global(fig, ax, group, driver, row, scale)
            if col in (0, 2):
                ax.set_xlabel(label, labelpad=.6)
    fig.savefig(outfile)
    plt.close(fig)


if __name__ == '__main__':
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 8.1, 'xtick.labelsize': 7.0, 'ytick.labelsize': 7.0,
                         'pdf.fonttype': 42, 'axes.linewidth': .56,
                         'axes.unicode_minus': True})
    data = predictors()
    source = pd.concat([binned_ssc(data, x, group) for x in AXES for group in (False, True)])
    output = ROOT / 'figures'
    output.mkdir(exist_ok=True)
    plot(source, list(AXES)[:6], output / 'ed5_wave_tide_river.pdf')
    plot(source, list(AXES)[6:], output / 'ed6_climate_human.pdf')
