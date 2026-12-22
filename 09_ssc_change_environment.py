from pathlib import Path
import string

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from cmocean.cm import turbid
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from pyproj import Geod

ROOT = Path(__file__).resolve().parent
COLUMNS = [
    ("wind_wave_trend", "ssc_trend_ww", "mean_wind_wave_height_m", "ssc_mean_ww"),
    ("sea_level_trend", "ssc_trend_sla", "mean_sea_level_anomaly_mm", "ssc_mean_sla"),
    ("swell_trend", "ssc_trend_ww", "mean_swell_height_m", "ssc_mean_ww"),
    ("precip_trend", "ssc_trend", "mean_precip_mm", "ssc_mean_precip"),
]
GROUPS = ["All", "Muddy", "Sandy", "Rocky"]
LABELS = [
    "Wind-wave height trend (m decade$^{-1}$)", "Sea-level trend (mm yr$^{-1}$)",
    "Swell height trend (m decade$^{-1}$)", "Precipitation trend (mm decade$^{-1}$)",
]
X_STEP = [[.02, .01, .02, .02], [1, 1, 1, 1], [.01, .01, .01, .01], [25, 20, 20, 25]]
Y_STEP = [[1, 5, .5, .2], [1, 5, 1, .2], [.5, 5, 1, .2], [1, 2.5, 1, .25]]
INK = "#231f20"
SCALES = [
    ((-0.04625966005287305, 0.040562395858676645), (-1.7816706227290453, 3.1988002483201767), (15.0, 25.0, 40.0)),
    ((-0.03422972693791526, 0.03581526299503326), (-10.906598604796264, 16.709245247137932), (75.0, 100.0, 130.0)),
    ((-0.0433990035600516, 0.03802201171634093), (-1.446295293729592, 1.4643603610451803), (25.0, 30.0, 35.0)),
    ((-0.05260241210533173, 0.0456471591109276), (-0.8543266944650814, 0.42092394306787095), (5.0, 10.0, 17.5)),
    ((0.47864840436697903, 6.993320616701975), (-2.1396679562931893, 3.1082891266874024), (25.0, 35.0, 45.0)),
    ((0.6182429161624743, 6.929748609751954), (-10.29460840044059, 15.782034552076787), (55.0, 90.0, 140.0)),
    ((0.2789668263839137, 7.04879849090209), (-1.8802126969291737, 3.008503011858552), (20.0, 30.0, 50.0)),
    ((0.7625513715528244, 5.47237917012883), (-0.48393262723474056, 0.6063423859711022), (8.0, 12.0, 16.0)),
    ((-0.03068296519264403, 0.03296271386712145), (-2.032762466546314, 1.7308019053429473), (9.044054254220251, 20.0, 50.0)),
    ((-0.018438788427882664, 0.028479613034770132), (-11.564910285716808, 9.560985563160951), (55.0, 85.0, 135.0)),
    ((-0.024974833044561752, 0.033356607012729), (-2.5032183615222556, 2.675852238585776), (20.0, 30.0, 40.0)),
    ((-0.03568099922746917, 0.03443547711668266), (-0.8145698666683255, 0.6529140006877282), (4.0, 8.0, 24.0)),
    ((-79.25461937987207, 100.10549545085067), (-2.3011279442569426, 2.588351418946816), (7.538611791349095, 15.0, 60.0)),
    ((-46.50555466311057, 81.31837367546257), (-7.746274935819484, 12.339293997589317), (80.0, 105.0, 135.0)),
    ((-38.73581818259503, 63.910821582977555), (-2.5286824187436916, 2.695299250569156), (25.0, 35.0, 50.0)),
    ((-81.43127619750148, 93.16407136093322), (-0.9616634245873565, 0.8980976959393056), (4.0, 8.0, 24.0)),
]

LEGEND_POSITIONS = [
    ((.045, .717), (.261, .717)), ((.045, .717), (.261, .717)),
    ((.189, .717), (.639, .045)), ((.189, .717), (.711, .717)),
    ((.531, .717), (.747, .717)), ((.531, .717), (.747, .717)),
    ((.531, .717), (.747, .717)), ((.099, .717), (.423, .717)),
    ((.531, .045), (.747, .045)), ((.531, .045), (.747, .045)),
    ((.495, .717), (.711, .717)), ((.243, .045), (.639, .045)),
    ((.243, .717), (.459, .717)), ((.495, .717), (.711, .717)),
    ((.495, .717), (.711, .717)), ((.531, .045), (.747, .045)),
]
FIT_POSITIONS = [
    (.688966, .038980), (.718950, .038980), (.688207, .852145), (.689614, .038980),
    (.696110, .040742), (.726094, .040742), (.666774, .040742), (.703902, .853907),
    (.045974, .852133), (.718950, .321808), (.045215, .852133), (.689614, .852133),
    (.688966, .040729), (.047381, .853894), (.045215, .853894), (.689614, .853894),
]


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


MONTHS = pd.period_range("1999-12", "2019-11", freq="M")


def quarterly(points, cells, field):
    matrix, ids = nearby(*points.T, cells["longitude"][:], cells["latitude"][:])
    values = cells[field][:][ids]
    precipitation = field == "precipitation_m"
    if precipitation:
        values *= 1000 * MONTHS.days_in_month.to_numpy()
    n = len(points)
    out = np.empty((n, 80))
    for i in range(0, n, 8192):
        monthly = radius_mean(matrix[i:i+8192], values)
        seasons = monthly.reshape(-1, 80, 3)
        out[i:i+8192] = seasons.sum(axis=2) if precipitation else seasons.mean(axis=2)
    return out


DATES = np.array([f"{year}-{month:02d}-15" for year in range(2000, 2020)
                  for month in (1, 4, 7, 10)], dtype="datetime64[D]")
YEARS = (DATES - DATES[0]).astype(float) / 365.2425
QUARTERS = [f"{year}_{s}" for year in range(2000, 2020) for s in ("DJF", "MAM", "JJA", "SON")]


def eligible(valid):
    first = np.where(valid, YEARS, np.inf).min(axis=1)
    last = np.where(valid, YEARS, -np.inf).max(axis=1)
    return ((valid.sum(axis=1) >= 40) & (valid.reshape(-1, 20, 4).sum(axis=1).min(axis=1) >= 8)
            & (valid[:, :20].sum(axis=1) >= 8) & (valid[:, -20:].sum(axis=1) >= 8)
            & (last - first >= 15))


I, J = np.triu_indices(80, 1)
SAME = I % 4 == J % 4
I, J = I[SAME], J[SAME]


def sen(q):
    slopes = (q[:, J] - q[:, I]) / (YEARS[J] - YEARS[I])
    return np.nanmedian(slopes, axis=1)


def matched_segments():
    cols = ["segment_id", "longitude", "latitude", "geomorphic_setting", "footprint_id"]
    seg = pd.read_csv(ROOT / "data/ssc_change.csv", index_col="segment_id",
                      usecols=cols, float_precision="round_trip")
    points, node = np.unique(seg[["longitude", "latitude"]].to_numpy(), axis=0, return_inverse=True)
    seg["node"] = node
    with Dataset(ROOT / "data/environment.nc") as ds:
        ds.set_auto_mask(False)
        fields = [quarterly(points, ds["waves"], "wind_wave_height_m"),
                  ds["sea_level/sla_mm"][:],
                  quarterly(points, ds["waves"], "swell_height_m"),
                  quarterly(points, ds["precipitation"], "precipitation_m")]

    parts = []
    for ssc in pd.read_csv(ROOT / "data/ssc_change.csv", index_col="segment_id",
                           usecols=["segment_id", *QUARTERS], chunksize=4096, float_precision="round_trip"):
        q = ssc[QUARTERS].to_numpy(float)
        ok = eligible(np.isfinite(q))
        if not ok.any():
            continue
        q = q[ok]
        frame = seg.loc[ssc.index[ok]].copy()
        wind_support = None
        for idx, (x, y, size, colour) in enumerate(COLUMNS):
            v = fields[idx][frame.footprint_id if idx == 1 else frame.node]
            common = np.isfinite(q) & np.isfinite(v)
            take = eligible(common)
            values = np.where(common[take], v[take], np.nan)
            frame.loc[take, x] = sen(values) * (1 if idx == 1 else 10)
            frame.loc[take, size] = np.nanmean(values, axis=1)
            if x == 'wind_wave_trend':
                wind_support = common
            elif x == 'swell_trend':
                if not np.array_equal(common, wind_support):
                    raise ValueError('Wind waves and swell have different quarterly coverage')
                continue
            response = np.where(common[take], q[take], np.nan)
            frame.loc[take, y] = sen(response) * 10
            frame.loc[take, colour] = np.nanmean(response, axis=1)
        parts.append(frame)
    return pd.concat(parts)


def block_ids(frame, degrees):
    lon = np.floor(((frame.longitude.to_numpy() + 180) % 360) / degrees)
    lat = np.floor(np.minimum(frame.latitude.to_numpy() + 90, np.nextafter(180., 0)) / degrees)
    return (lon * np.ceil(180 / degrees) + lat).astype(int)


def summarize(data, x, y, size, colour):
    frame = data[["longitude", "latitude", x, y, size, colour]].dropna(subset=[x, y]).copy()
    edges = np.unique(np.quantile(frame[x], np.linspace(0, 1, 21)))
    frame["bin"] = np.searchsorted(edges[1:-1], frame[x], side="right")
    bins = frame.groupby("bin")[[x, y, size, colour]].mean()
    bins.columns = ["driver", "ssc", "level", "colour"]
    blocks = frame.groupby(["bin", block_ids(frame, 4)]).size().groupby(level=0)
    supported = (blocks.sum() >= 50) & (blocks.size() >= 5) & (blocks.max() / blocks.sum() <= 0.5)

    ids, inverse = np.unique(block_ids(frame, 0.5), return_inverse=True)
    n_blocks = len(ids)
    counts = np.zeros((n_blocks, len(edges) - 1), dtype=int)
    totals = np.zeros_like(counts, dtype=float)
    indices = (inverse, frame["bin"].to_numpy())
    np.add.at(counts, indices, 1)
    np.add.at(totals, indices, frame[y].to_numpy())
    rng = np.random.default_rng(20261019)
    draws = rng.multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), size=1000)
    weights = draws @ counts.astype(float)
    samples = np.divide(draws @ totals, weights, out=np.full_like(weights, np.nan),
                        where=weights > 0)
    intervals = np.nanquantile(samples, [0.025, 0.975], axis=0)
    intervals[:, ((counts > 0).sum(axis=0) < 20) | (np.isfinite(samples).sum(axis=0) < 900)] = np.nan
    bins["low"], bins["high"] = intervals[:, bins.index]
    return bins.loc[supported], len(frame)


def format_tick(x, _):
    return "0" if abs(x) < 1e-10 else f"{x:g}".replace("-", "−")


def panel_keys(ax, index, points, ticks, limits):
    colour, size = LEGEND_POSITIONS[index]
    x, y = colour
    ax.text(x, y+.246, "SSC", transform=ax.transAxes, fontsize=6.35, va="top")
    ax.text(x, y+.191, "mg L$^{-1}$", transform=ax.transAxes, fontsize=5.45, va="top")
    key = ax.inset_axes([x+.004, y+.007, .035, .109], zorder=6)
    bar = ax.figure.colorbar(points, cax=key, ticks=ticks)
    bar.ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:.3g}"))
    bar.ax.tick_params(direction="out", length=1.5, width=.35, pad=1.6, labelsize=5.5)
    bar.minorticks_off()
    bar.outline.set_edgecolor("black")
    bar.outline.set_linewidth(.36)

    x, y = size
    name, unit = [("Mean $H_s$", "m"), ("Mean SLA", "mm"),
                  ("Mean $H_s$", "m"), ("Mean $P$", "mm")][index // 4]
    ax.text(x, y+.246, name, transform=ax.transAxes, va="top", fontsize=6.35)
    ax.text(x, y+.191, unit, transform=ax.transAxes, va="top", fontsize=5.3)
    for pos, v, area in zip([.114, .062, .010], np.linspace(*limits, 3), [6.2, 16.74, 27.28]):
        ax.scatter(x+.023, y+pos, s=area, facecolor="white", edgecolor=INK, linewidth=.49,
                   transform=ax.transAxes, zorder=7, clip_on=False)
        ax.text(x+.069, y+pos, f"{v:.3g}", fontsize=5.6, va="center", transform=ax.transAxes, zorder=7)


def draw_panel(ax, bins, n, row, col):
    index = 4 * row + col
    xlim, ylim, ticks = SCALES[index]
    ax.set(xlim=xlim, ylim=ylim)
    ax.tick_params(which="both", direction="in", top=True, right=True, pad=2.8)
    ax.tick_params(which="major", length=3.45, width=.54, labelsize=7)
    ax.tick_params(which="minor", length=1.97, width=.51)
    for axis, steps in [(ax.xaxis, X_STEP), (ax.yaxis, Y_STEP)]:
        axis.set_major_locator(ticker.MultipleLocator(steps[row][col]))
        axis.set_minor_locator(ticker.AutoMinorLocator(2))
        axis.set_major_formatter(ticker.FuncFormatter(format_tick))
    ax.axhline(0, color="#838383", lw=.52, zorder=0)
    if xlim[0] < 0 < xlim[1]:
        ax.axvline(0, color="#999999", lw=.45, zorder=0)

    x, y = bins.driver.to_numpy(), bins.ssc.to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    r2 = np.corrcoef(x, y)[0, 1] ** 2
    ends = np.array([x.min(), x.max()])
    ax.plot(ends, intercept + slope * ends, color="#50616f", lw=.8, ls=(0, (3, 2)), zorder=1.3)
    ci = bins.dropna(subset=["low", "high"])
    ax.vlines(ci.driver, ci.low, ci.high, color=INK, lw=.63, zorder=2)
    half = np.ptp(x) * .006
    for bound in (ci.low, ci.high):
        ax.hlines(bound, ci.driver-half, ci.driver+half, color=INK, lw=.53, zorder=2)

    limits = bins.level.min(), bins.level.max()
    areas = 6.2 + 21.08 * colors.Normalize(*limits, clip=True)(bins.level.to_numpy())
    norm = colors.LogNorm(ticks[0], ticks[-1], clip=True)
    points = ax.scatter(x, y, s=areas, c=bins.colour, cmap=turbid, norm=norm,
                        edgecolor=INK, linewidth=.50, zorder=3)
    panel_keys(ax, index, points, ticks, limits)
    ax.text(*FIT_POSITIONS[index], f"R² = {r2:.3f}\nN = {n:,}", transform=ax.transAxes,
            va="bottom", ha="left", fontsize=6.65, linespacing=1.13, color=INK)
    ax.set_xlabel(LABELS[row], fontsize=7.1, labelpad=3)
    if col == 0:
        ax.set_ylabel("SSC trend (mg L$^{-1}$ decade$^{-1}$)", fontsize=7.2, labelpad=4.4)
    ax.text(.003, 1.034, string.ascii_lowercase[index], fontsize=10.3, fontweight="bold",
            transform=ax.transAxes, va="bottom", ha="left")
    if row == 0:
        ax.text(.5, 1.16, GROUPS[col] + " coasts", ha="center", va="bottom",
                fontsize=9.3, transform=ax.transAxes)


def main():
    data = matched_segments()
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 7.3, "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": .59,
                         "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
                         "mathtext.fontset": "stixsans"})
    fig, axes = plt.subplots(4, 4, figsize=(9.8, 10.9), dpi=150)
    fig.subplots_adjust(left=.079, right=.987, bottom=.048, top=.932, wspace=.256, hspace=.37)
    for i, fields in enumerate(COLUMNS):
        for j, group in enumerate(GROUPS):
            subset = data if group == "All" else data[data.geomorphic_setting == group]
            bins, n = summarize(subset, *fields)
            draw_panel(axes[i, j], bins, n, i, j)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "ed9_ssc_change_drivers.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
