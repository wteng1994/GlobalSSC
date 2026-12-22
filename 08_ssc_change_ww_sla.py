from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors, patheffects
from matplotlib.colors import LogNorm, TwoSlopeNorm
from matplotlib.path import Path as MapPath
from matplotlib.patches import PathPatch, Polygon
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from pygam import LinearGAM, s
from pyproj import Geod, Proj
from scipy.sparse import csr_matrix
from scipy.spatial import Delaunay, cKDTree


ROOT = Path(__file__).resolve().parent
NAMES = {"All": "fig3_ssc_trends", "Muddy": "ed10_muddy", "Sandy": "ed11_sandy", "Rocky": "ed12_rocky"}
TITLES = {"SSC": "SSC trend", "WW": "$H_s$ (wind) trend", "SLA": "Sea-level trend"}
UNITS = {"SSC": "mg L$^{-1}$ decade$^{-1}$", "WW": "m decade$^{-1}$", "SLA": "mm yr$^{-1}$"}
COLUMNS = {"WW": ("wind_wave_trend", "ssc_trend_ww", "ssc_mean_ww", "sea_level_trend_joint"),
           "SLA": ("sea_level_trend", "ssc_trend_sla", "ssc_mean_sla", "wind_wave_trend")}
MAP_LIMITS = {
    "All":   ((30, 0.5), (0.05, 0.005), (-1.5, 7.5)),
    "Muddy": ((50, 2.0), (0.04, 0.005), (-1.0, 7.5)),
    "Sandy": ((20, 0.5), (0.05, 0.005), (-2.0, 7.5)),
    "Rocky": ((10, 0.2), (0.05, 0.005), (-0.5, 7.0)),
}
PAIR_SCALES = {
    "All":   (((3, 4.5), (15, 25, 35)),  ((-0.015, 0.015), (25, 35, 45))),
    "Muddy": (((3, 5), (80, 100, 120)),  ((-0.01, 0.005), (55, 85, 135))),
    "Sandy": (((3.5, 4.35), (25, 30, 35)), ((-0.015, 0.005), (25, 30, 40))),
    "Rocky": (((2.5, 5), (6, 10, 16)),   ((-0.025, 0.025), (7.5, 10.5, 15))),
}


DATES = np.array([f"{year}-{month:02d}-15" for year in range(2000, 2020)
                  for month in (1, 4, 7, 10)], dtype="datetime64[D]")
YEARS = (DATES - DATES[0]).astype(float) / 365.2425
QUARTERS = [f"{year}_{s}" for year in range(2000, 2020) for s in ("DJF", "MAM", "JJA", "SON")]
I, J = np.triu_indices(80, 1)
SAME = I % 4 == J % 4
I, J = I[SAME], J[SAME]


def eligible(valid):
    first = YEARS[valid.argmax(axis=1)]
    last = YEARS[-1 - valid[:, ::-1].argmax(axis=1)]
    return ((valid.sum(axis=1) >= 40) & (valid.reshape(-1, 20, 4).sum(axis=1).min(axis=1) >= 8)
            & (valid[:, :20].sum(axis=1) >= 8) & (valid[:, -20:].sum(axis=1) >= 8)
            & (last - first >= 15))


def sen(q):
    slopes = (q[:, J] - q[:, I]) / (YEARS[J] - YEARS[I])
    return np.nanmedian(slopes, axis=1)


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


def wind_wave_quarters(points, waves):
    matrix, ids = nearby(*points.T, waves["longitude"][:], waves["latitude"][:])
    values = waves["wind_wave_height_m"][:][ids]
    n = len(points)
    out = np.empty((n, 80))
    for i in range(0, n, 8192):
        monthly = radius_mean(matrix[i:i+8192], values)
        seasons = monthly.reshape(-1, 80, 3)
        out[i:i+8192] = seasons.mean(axis=2)
    return out


def map_inputs(ds):
    geo = ds["robinson"]
    boundary = np.column_stack([geo["boundary_x"][:], geo["boundary_y"][:]])
    x, y = boundary.T
    maps = {"boundary": boundary, "land": np.column_stack([geo["x"][:], geo["y"][:]]),
            "codes": geo["code"][:], "extent": [x.min(), x.max(), y.min(), y.max()]}
    grid = ds["trend_maps"]
    lon, lat = grid["longitude"][:], grid["latitude"][:]
    x, y = Proj(proj="robin")(lon, lat)
    cells = np.column_stack([lon, lat, x, y, grid["trend"][:], grid["p"][:], grid["ssc_mg_l"][:]])
    setting, variable = grid["setting"][:], grid["variable"][:]
    for i, coast in enumerate(NAMES):
        for j, key in enumerate(("SSC", "WW", "SLA")):
            maps[f"{coast}_{key}"] = cells[(setting == i) & (variable == j)]
    return maps


def paired_trends(data, ssc, wind, wind_id, sea, sea_id):
    parts = []
    for start in range(0, len(data), 4096):
        rows = slice(start, start+4096)
        q = ssc[rows]
        frame = data.iloc[rows].copy()
        ww, sla = wind[wind_id[rows]], sea[sea_id[rows]]
        for driver, values in [("WW", ww), ("SLA", sla)]:
            x, y, level, _ = COLUMNS[driver]
            common = np.isfinite(q) & np.isfinite(values)
            valid = eligible(common)
            if valid.any():
                u = np.where(common[valid], values[valid], np.nan)
                v = np.where(common[valid], q[valid], np.nan)
                frame.loc[valid, x] = sen(u) * (10 if driver == "WW" else 1)
                frame.loc[valid, y] = sen(v) * 10
                frame.loc[valid, level] = np.nanmean(v, axis=1)
        joint = np.isfinite(q) & np.isfinite(ww) & np.isfinite(sla)
        valid = eligible(joint)
        if valid.any():
            if not np.array_equal(joint[valid], (np.isfinite(q) & np.isfinite(ww))[valid]):
                raise ValueError("The joint and wind-wave quarter masks differ")
            matched = np.where(joint[valid], sla[valid], np.nan)
            frame.loc[valid, "sea_level_trend_joint"] = sen(matched)
        parts.append(frame)
    return pd.concat(parts)


def analysis():
    cols = ["segment_id", "longitude", "latitude", "geomorphic_setting", "footprint_id"]
    segments, observations = [], []
    for part in pd.read_csv(ROOT / "data/ssc_change.csv", index_col="segment_id", usecols=cols + QUARTERS,
                            chunksize=16384, float_precision="round_trip"):
        q = part[QUARTERS].to_numpy()
        keep = eligible(np.isfinite(q))
        segments.append(part.loc[keep, cols[1:]])
        observations.append(q[keep])
    data = pd.concat(segments)
    ssc = np.vstack(observations)
    del observations
    points, wind_id = np.unique(data[["longitude", "latitude"]].to_numpy(), axis=0, return_inverse=True)
    sea_id = data.pop("footprint_id").to_numpy()
    with Dataset(ROOT / "data/environment.nc") as ds:
        ds.set_auto_mask(False)
        maps = map_inputs(ds)
        wind = wind_wave_quarters(points, ds["waves"])
        sea = ds["sea_level/sla_mm"][:]
    return maps, paired_trends(data, ssc, wind, wind_id, sea, sea_id)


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


SURFACE_SCALES = {
    "All": ((-1, 2.5), (-2, 4), (15, 25, 45), [-0.5, 0, 0.5, 1]),
    "Muddy": ((-6, 15), (-15, 15), (55, 90, 150), [-5, -2.5, 0, 2.5, 5]),
    "Sandy": ((-0.4, 0.8), (-2.5, 2), (20, 30, 40), [-0.25, 0, 0.25, 0.5]),
    "Rocky": ((-0.4, 0.25), (-0.8, 1), (4, 8, 24), [-0.2, -0.1, 0, 0.1, 0.2]),
}


def octiles(values):
    edges = np.unique(np.quantile(values, np.linspace(0, 1, 9)))
    return 1 + np.searchsorted(edges[1:-1], values, side="right")


def joint_cells(data):
    membership = pd.DataFrame({
        "sla_bin": octiles(data.sea_level_trend_joint),
        "ww_bin": octiles(data.wind_wave_trend),
        "block": block_ids(data, 4),
    }, index=data.index)
    groups = data.groupby([membership.sla_bin, membership.ww_bin])
    cells = groups.agg(x=("sea_level_trend_joint", "mean"), y=("wind_wave_trend", "mean"),
                       z=("ssc_trend_ww", "mean"), ssc_level=("ssc_mean_ww", "mean"),
                       n=("ssc_trend_ww", "count"))
    counts = membership.value_counts(sort=False).groupby(level=[0, 1])
    cells["supported"] = (cells.n >= 50) & (counts.size() >= 5) & (counts.max() / cells.n <= 0.5)
    return cells


def fit_surface(cells):
    xy = cells[["x", "y"]].to_numpy()
    z = cells.z.to_numpy()
    centre, scale = xy.mean(axis=0), xy.std(axis=0)
    standardized = (xy - centre) / scale
    model = LinearGAM(s(0, n_splines=6) + s(1, n_splines=6), lam=0.3).fit(standardized, z)
    predictions = model.predict(standardized)
    r2 = 1 - np.sum((z - predictions) ** 2) / np.sum((z - z.mean()) ** 2)
    margin = np.ptp(xy, axis=0) * 0.12
    x, y = np.linspace(xy.min(axis=0) - margin, xy.max(axis=0) + margin, 121).T
    xx, yy = np.meshgrid(x, y)
    grid = (np.column_stack((xx.ravel(), yy.ravel())) - centre) / scale
    inside = (Delaunay(standardized).find_simplex(grid) >= 0).reshape(xx.shape)
    surface = model.predict(grid).reshape(xx.shape)
    return xx, yy, surface, inside, r2


def colour_bar(ax, artist, rect, ticks, fontsize=10):
    bar = ax.figure.colorbar(artist, cax=ax.inset_axes(rect), ticks=ticks)
    bar.set_ticklabels([f"{value:.3g}" for value in ticks])
    bar.minorticks_off()
    bar.ax.tick_params(labelsize=fontsize, width=0.65, length=3, pad=2)
    bar.outline.set_linewidth(0.55)
    return bar


def draw_joint(ax, data, name):
    data = data.dropna(subset=["sea_level_trend_joint", "wind_wave_trend", "ssc_trend_ww"])
    cells = joint_cells(data)
    cells = cells.loc[cells.supported]
    fit_limits, obs_limits, sizes, contours = SURFACE_SCALES[name]
    xx, yy, surface, inside, r2 = fit_surface(cells)
    norm = TwoSlopeNorm(0, *fit_limits)
    field = ax.pcolormesh(xx, yy, surface, cmap="RdBu_r", norm=norm,
                         shading="nearest", rasterized=True, zorder=0)
    outside = ~inside[::4, ::4]
    ax.scatter(xx[::4, ::4][outside], yy[::4, ::4][outside], color="#52616b",
               s=0.55, alpha=0.30, linewidths=0, zorder=1)
    ax.text(0.025, 0.025, "Stippling marks extrapolation", transform=ax.transAxes,
            fontsize=7.2, bbox=dict(fc="white", ec="none", alpha=0.82, pad=1.4), zorder=7)
    ax.contour(xx, yy, inside.astype(float), levels=[0.5], colors=["#71828a"],
               linewidths=0.5, zorder=2)
    lines = ax.contour(xx, yy, np.where(inside, surface, np.nan), levels=contours,
                       colors=["#222" if v == 0 else "#46555d" for v in contours],
                       linewidths=[1.05 if v == 0 else 0.70 for v in contours],
                       linestyles=["dashed" if v < 0 else "solid" for v in contours], zorder=2)
    for label in ax.clabel(lines, fmt="%g", fontsize=8.5):
        label.set_path_effects([patheffects.withStroke(linewidth=2, foreground="white", alpha=0.85)])
    size = LogNorm(sizes[0], sizes[-1], clip=True)
    area = (12 + 28 * size(cells.ssc_level)) * 1.6 * 0.65
    dots = ax.scatter(cells.x, cells.y, s=area, c=cells.z, cmap="RdBu_r",
                      norm=TwoSlopeNorm(0, *obs_limits), edgecolors="#222", linewidths=0.25, zorder=4)
    ax.set(xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),
           xlabel="Sea-level trend (mm yr$^{-1}$)", ylabel="$H_s$ (wind) trend (m decade$^{-1}$)")
    ax.text(0.025, 0.975, f"R² = {r2:.3f}\nN = {len(data):,}", transform=ax.transAxes,
            ha="left", va="top", color="#151515", fontsize=10.8,
            bbox=dict(fc="white", ec="none", alpha=0.89, pad=1.6), zorder=7)
    legend = ax.inset_axes([1.025, 0.72, 0.21, 0.28])
    legend.set(xlim=(0, 1), ylim=(0, 1))
    legend.axis("off")
    legend.text(0, 0.99, "SSC", fontsize=10, va="top")
    legend.text(0, 0.82, "mg L$^{-1}$", fontsize=8, va="top")
    for y, v in zip([0.62, 0.36, 0.10], sizes):
        legend.scatter(0.15, y, s=(12 + 28 * size(v)) * 1.6 * 0.65, facecolors="none",
                       edgecolors="#222", linewidths=0.7)
        legend.text(0.43, y, f"{v:.3g}", fontsize=8.8, va="center")
    for artist, ypos, title in [(field, 0.37, "Fit"), (dots, 0.055, "Obs")]:
        bar = colour_bar(ax, artist, [1.025, ypos, 0.045, 0.22], [artist.norm.vmin, 0, artist.norm.vmax])
        bar.ax.set_title(title, fontsize=10, pad=3)


def inset(ax, rect):
    legend = ax.inset_axes(rect, zorder=7)
    legend.axis("off")
    legend.set(xlim=(0, 1), ylim=(0, 1))
    return legend


def draw_map(ax, maps, coast, key):
    x0, x1, y0, y1 = maps["extent"]
    ax.set(xlim=(x0, x1), ylim=(y0, y1))
    ax.set_axis_off()
    boundary = Polygon(maps["boundary"], facecolor="white", edgecolor="none", zorder=-1)
    ax.add_patch(boundary)
    land = PathPatch(MapPath(maps["land"], maps["codes"]), facecolor="#f4f4f4",
                     edgecolor="#8c8d88", lw=0.22, zorder=0)
    ax.add_patch(land)
    land.set_clip_path(boundary)

    table = maps[f"{coast}_{key}"]
    x, y, value, p = table[:, 2:6].T
    lo, hi = MAP_LIMITS[coast][("SSC", "WW", "SLA").index(key)]
    if key == "SLA":
        norm = colors.Normalize(lo, hi, clip=True)
        ticks = [lo, (lo + hi) / 2, hi]
    else:
        norm = colors.SymLogNorm(linthresh=hi, vmin=-lo, vmax=lo)
        ticks = [-lo, 0, lo]
    area = 6.2
    if key == "SSC":
        level = table[:, 6]
        valid = np.isfinite(level) & (level > 0)
        size = colors.LogNorm(*np.quantile(level[valid], [0.05, 0.95]), clip=True)
        area = np.full(len(level), 17.5)
        area[valid] = 5 + 25 * size(level[valid])
    points = ax.scatter(x, y, c=value, cmap="RdBu_r", norm=norm, s=area, edgecolors="none",
                        alpha=0.94, zorder=3, rasterized=True)
    points.set_clip_path(boundary)
    if key == "SSC":
        sig = p < 0.05
        rings = ax.scatter(x[sig], y[sig], s=area[sig], facecolors="none",
                           edgecolors="#111", linewidths=0.35, zorder=4, rasterized=True)
        rings.set_clip_path(boundary)
        legend = inset(ax, [0.07, 0.08, 0.18, 0.35])
        legend.text(0.015, 0.99, r"$\Delta$SSC", fontsize=10.5, va="top")
        legend.text(0.015, 0.83, "change", fontsize=8.5, va="top")
        legend.text(0.52, 0.99, "SSC", fontsize=10.5, va="top")
        legend.text(0.52, 0.83, "mg L$^{-1}$", fontsize=8.5, va="top")
        colour_bar(legend, points, [0.02, 0.10, 0.14, 0.55], ticks)
        for position, v in zip([0.65, 0.375, 0.10], [10, 30, 100]):
            legend.scatter(0.55, position, s=5 + 25 * size(v), facecolors="none", edgecolors="#222", linewidths=0.7)
            legend.text(0.70, position, str(v), fontsize=10, va="center")
        ax.text(0.11, 0.025, "Black rim: p < 0.05", fontsize=10, transform=ax.transAxes)
    else:
        bar = colour_bar(ax, points, [0.075, 0.16, 0.028, 0.24], ticks)
        bar.ax.set_title(f"{TITLES[key]}\n({UNITS[key]})", loc="left", fontsize=9,
                         linespacing=1.5, pad=8)
    ax.add_patch(Polygon(maps["boundary"], fill=False, edgecolor="#363636", lw=0.78, zorder=6, clip_on=False))


def pair_legend(ax, points, driver, coast, size, sizes):
    wave = driver == "WW"
    left = 0.035 if wave else 0.51
    bottom = 0.11 if wave and coast == "Rocky" else 0.61
    legend = inset(ax, [left, bottom, 0.46, 0.36])
    legend.text(0.035, 0.99, "SL trend" if wave else r"$\Delta H_s$ (wind)", fontsize=10, va="top")
    legend.text(0.035, 0.79, UNITS["SLA" if wave else "WW"], fontsize=8.2, va="top")
    low, high = points.norm.vmin, points.norm.vmax
    colour_bar(legend, points, [0.04, 0.10, 0.135, 0.49], [low, (low + high) / 2, high], 9.5)
    legend.text(0.54, 0.99, "SSC", fontsize=10, va="top")
    legend.text(0.54, 0.79, "mg L$^{-1}$", fontsize=7.5, va="top")
    for ypos, v in zip([0.59, 0.345, 0.10], sizes):
        legend.scatter(0.61, ypos, s=(20 + 68 * size(v)) * 1.6, facecolors="none",
                       edgecolors="#222", linewidths=0.95)
        legend.text(0.76, ypos, f"{v:.3g}", fontsize=9.5, va="center")


def draw_pair(ax, data, driver, coast):
    fields = COLUMNS[driver]
    bins, n = summarize(data, *fields)
    x, y = bins.driver.to_numpy(), bins.ssc.to_numpy()
    slope, intercept = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - intercept - slope * x) ** 2) / np.sum((y - y.mean()) ** 2)
    limits, sizes = PAIR_SCALES[coast][0 if driver == "WW" else 1]
    norm = colors.Normalize(*limits, clip=True)
    size = colors.LogNorm(sizes[0], sizes[-1], clip=True)
    half = np.ptp(x) * 0.006
    ax.vlines(x, bins.low, bins.high, color="#252525", lw=1.1, zorder=1)
    for end in (bins.low, bins.high):
        ax.hlines(end, x - half, x + half, color="#252525", lw=0.88, zorder=1)
    fit_x = np.array([x.min(), x.max()])
    ax.plot(fit_x, intercept + slope * fit_x, color="#33414b", lw=1.28, ls=(0, (4.2, 2.4)), zorder=2)
    points = ax.scatter(x, y, c=bins.colour, s=(20 + 68 * size(bins.level)) * 1.6,
                        cmap="RdBu_r", norm=norm, edgecolors="#263238", linewidths=0.95, zorder=4)
    ax.axhline(0, color="#838383", lw=0.68)
    if x.min() < 0 < x.max():
        ax.axvline(0, color="#838383", lw=0.68)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    raw = data[list(fields[:2])].dropna()
    background = raw.sample(min(30000, len(raw)), random_state=731).sort_index()
    ax.scatter(background.iloc[:, 0], background.iloc[:, 1], s=0.2, c="#d3d7da", alpha=0.16,
               linewidths=0, zorder=0.4, rasterized=True)
    ax.set(xlim=xlim, ylim=ylim, xlabel=f"{TITLES[driver]} ({UNITS[driver]})", ylabel=f"{TITLES['SSC']} ({UNITS['SSC']})")
    left = driver == "SLA"
    ax.text(0.025 if left else 0.975, 0.035, f"R² = {r2:.3f}\nN = {n:,}", transform=ax.transAxes,
            ha="left" if left else "right", va="bottom", fontsize=10.8, color="#151515",
            bbox=dict(fc="white", ec="none", alpha=0.86, pad=1.5), zorder=6)
    pair_legend(ax, points, driver, coast, size, sizes)


def title(ax, letter, text, map_panel=False):
    ax.set_title(r"$\mathbf{" + letter + "}$  " + text, loc="left", fontsize=13.2,
                 pad=-2.7 if map_panel else 8, color="#151515")
    if not map_panel:
        ax.set_box_aspect(1)
        ax.grid(False)
        ax.tick_params(direction="in", top=True, right=True, length=3.4, width=0.8,
                       labelsize=10.7, color="#303030", labelcolor="#101010")
        for spine in ax.spines.values():
            spine.set_linewidth(0.9)
            spine.set_edgecolor("#363636")
        ax.xaxis.label.set_size(11.5)
        ax.yaxis.label.set_size(11.5)


def main():
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    style = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
             "font.size": 11, "axes.linewidth": 0.85,
             "mathtext.fontset": "stix", "pdf.fonttype": 42, "savefig.facecolor": "white"}
    maps, data = analysis()
    with plt.rc_context(style):
        side, width, height = 3.136, 7.517900119627116, 3.26144
        fw, fh = 12.343900119627117, 12.138
        for coast, filename in NAMES.items():
            subset = data if coast == "All" else data.loc[data.geomorphic_setting.eq(coast)]
            fig = plt.figure(figsize=(fw, fh))
            for row, key in enumerate(["SSC", "WW", "SLA"]):
                bottom = 0.60 + (2 - row) * (side + 0.80)
                left = fig.add_axes([0.18 / fw, (bottom - (height - side) / 2) / fh, width / fw, height / fh])
                draw_map(left, maps, coast, key)
                title(left, "abc"[row], f"{TITLES[key]} ({UNITS[key]})", map_panel=True)
                right = fig.add_axes([(0.18 + width + 0.86) / fw, bottom / fh, side / fw, side / fh])
                if row < 2:
                    driver = ("WW", "SLA")[row]
                    draw_pair(right, subset, driver, coast)
                    title(right, "de"[row], TITLES[driver])
                else:
                    draw_joint(right, subset, coast)
                    title(right, "f", "$H_s$ (wind) + sea-level trends")
            fig.savefig(output / f"{filename}.pdf", dpi=290)
            if coast == "All":
                fig.savefig(output / f"{filename}.png", dpi=290)
            plt.close(fig)


if __name__ == "__main__":
    main()
