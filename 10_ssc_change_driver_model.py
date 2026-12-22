from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from pygam import l, s
from pygam.terms import Intercept, TermList
from pyproj import Geod
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.linalg import cho_factor, cho_solve
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SEED = 20261018
PREDICTORS = ["GT", "Slope", "WW", "SLA", "Swell", "Precipitation"]
K = 80
BOOTSTRAPS = 1000
COLOURS = {"Slope": "#ACAFB3", "GT": "#ACAFB3", "WW": "#D58232", "SLA": "#267FA8",
           "Swell": "#B3C6B7", "Precipitation": "#CBC9AC"}
PANELS = [
    ("single_predictor_r2", "Single-predictor models", "Single-predictor $R^2$"),
    ("shapley_r2", "Shapley", "Allocated $R^2$"),
    ("drop_one_r2", "Drop-one", "Drop in $R^2$ after predictor removal"),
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


def quarterly(matrix, values, precipitation=False):
    if precipitation:
        values *= 1000 * MONTHS.days_in_month.to_numpy()
    n = matrix.shape[0]
    out = np.empty((n, 80))
    for i in range(0, n, 8192):
        monthly = radius_mean(matrix[i:i+8192], values)
        seasons = monthly.reshape(-1, 80, 3)
        out[i:i+8192] = seasons.sum(axis=2) if precipitation else seasons.mean(axis=2)
    return out


DATES = np.array([f"{year}-{month:02d}-15" for year in range(2000, 2020)
                  for month in (1, 4, 7, 10)], dtype="datetime64[D]")
YEARS = (DATES - DATES[0]).astype(float) / 365.2425


def eligible(valid):
    first = np.where(valid, YEARS, np.inf).min(axis=1)
    last = np.where(valid, YEARS, -np.inf).max(axis=1)
    return ((valid.sum(axis=1) >= 40) & (valid.reshape(-1, 20, 4).sum(axis=1).min(axis=1) >= 8)
            & (valid[:, :20].sum(axis=1) >= 8) & (valid[:, -20:].sum(axis=1) >= 8)
            & (last - first >= 15))


def load_segments():
    path = ROOT / "data/ssc_change.csv"
    cols = ["segment_id", "longitude", "latitude", "geomorphic_setting", "coastal_slope", "footprint_id"]
    coast = pd.read_csv(path, usecols=cols, index_col="segment_id", float_precision="round_trip")
    coast.rename(columns={"geomorphic_setting": "GT"}, inplace=True)
    footprint = coast.pop("footprint_id").to_numpy()
    with Dataset(ROOT / "data/environment.nc") as ds:
        ds.set_auto_mask(False)
        sea = ds["sea_level"]["sla_mm"][:]
        if footprint.min() < 0 or footprint.max() >= len(sea):
            raise ValueError("Invalid sea-level footprint")
        points, inverse = np.unique(coast[["longitude", "latitude"]].to_numpy(), axis=0, return_inverse=True)
        waves, rain = ds["waves"], ds["precipitation"]
        matrix, ids = nearby(*points.T, waves["longitude"][:], waves["latitude"][:])
        ww = quarterly(matrix, waves["wind_wave_height_m"][:][ids])
        swell = quarterly(matrix, waves["swell_height_m"][:][ids])
        matrix, ids = nearby(*points.T, rain["longitude"][:], rain["latitude"][:])
        precipitation = quarterly(matrix, rain["precipitation_m"][:][ids], precipitation=True)
        del matrix

    i, j = np.triu_indices(80, 1)
    same = i % 4 == j % 4
    i, j = i[same], j[same]
    dt = YEARS[j] - YEARS[i]
    names = [f"{year}_{season}" for year in range(2000, 2020) for season in ("DJF", "MAM", "JJA", "SON")]
    result = []
    for number, part in enumerate(pd.read_csv(path, index_col="segment_id", usecols=["segment_id", *names],
                                              chunksize=4096, float_precision="round_trip")):
        ix = slice(number * 4096, (number + 1) * 4096)
        meta = coast.iloc[ix]
        if not part.index.equals(meta.index):
            raise ValueError("Inconsistent SSC segment order")
        pos = inverse[ix]
        q = {"WW": ww[pos], "Swell": swell[pos], "Precipitation": precipitation[pos],
             "SSC": part[names].to_numpy(float), "SLA": sea[footprint[ix]]}
        common = np.logical_and.reduce([np.isfinite(v) for v in q.values()])
        keep = eligible(common) & meta.coastal_slope.gt(0).to_numpy()
        if not keep.any():
            continue
        data = meta.loc[keep].copy()
        data["Slope"] = np.log10(data.pop("coastal_slope"))
        data["GT"] = data.GT.where(data.GT.isin(["Muddy", "Rocky", "Sandy"]), "Other")
        for name, values in q.items():
            series = np.where(common[keep], values[keep], np.nan)
            slopes = (series[:, j] - series[:, i]) / dt
            data[name] = np.nanmedian(slopes, axis=1) * (1 if name == "SLA" else 10)
        result.append(data)
    data = pd.concat(result)
    if len(data) != 588311 or not data.index.is_unique:
        raise ValueError("Unexpected common-quarter cohort")
    return data


def partition(data):
    x = data[["WW", "SLA", "Slope", "Precipitation", "Swell"]].to_numpy()
    x = np.clip(x, *np.quantile(x, [.01, .99], axis=0))
    z = (x - x.mean(0)) / x.std(0)
    gt = pd.get_dummies(data.GT, dtype=float)[["Muddy", "Other", "Rocky", "Sandy"]].to_numpy()
    model = MiniBatchKMeans(K, random_state=SEED, n_init=3, batch_size=8192, max_iter=150,
                            max_no_improvement=20, reassignment_ratio=.001)
    labels = model.fit_predict(np.column_stack([z, gt / np.sqrt(2)]))
    return labels, gt[:, 1:]


def cells(data, degrees):
    x = np.floor((data.longitude.to_numpy() + 180) % 360 / degrees)
    y = np.floor((data.latitude.to_numpy() + 90) / degrees)
    return np.unique(x + 360 / degrees * y, return_inverse=True)[1]


def summaries(data, labels, gt, repeats):
    block, region = cells(data, .5), cells(data, 4)
    nblocks = block.max() + 1
    ids, sizes = np.unique(np.stack([block, region, labels], axis=1), axis=0, return_counts=True)
    b, r, g = ids.T
    counts = [np.bincount(block * K + labels, weights=col, minlength=K*nblocks).reshape(-1, K)
              for col in gt.T]
    # Keep cluster assignments fixed. Only block multiplicities change.
    ordered = []
    for v in PREDICTORS[1:] + ["SSC"]:
        values = data[v].to_numpy()
        order = np.lexsort((values, labels))
        ordered.append((values[order], block[order]))
    rng = np.random.default_rng(SEED + K + 9)
    for rep in range(repeats + 1):
        mult = rng.multinomial(nblocks, np.full(nblocks, 1/nblocks)) if rep else np.ones(nblocks, int)
        support = np.bincount(r * K + g, weights=sizes * mult[b], minlength=(r.max()+1)*K).reshape(-1, K)
        total = support.sum(0)
        unique = np.bincount(g, weights=sizes * (mult[b] > 0))
        keep = (unique >= 50) & ((support > 0).sum(0) >= 10) & (support.max(0) <= .5 * total)
        if keep.sum() < 35:
            if not rep:
                raise ValueError("Insufficient groups")
            continue
        group = [(mult @ count)[keep] / total[keep] for count in counts]
        # Weighted medians reproduce both middle ranks when the count is even.
        mid = (np.cumsum(total) - total/2)[keep]
        for values, index in ordered:
            cum = np.cumsum(mult[index])
            left = np.searchsorted(cum, mid)
            right = np.searchsorted(cum, mid, side="right")
            group.append((values[left] + values[right])/2)
        yield np.column_stack(group), int(total[keep].sum())


def gam(group, lam=None, test=None):
    x, y = group[:, :-1], group[:, -1]
    mu, sd = x.mean(0), x.std(0)
    sd[sd < 1e-12] = 1
    z = (x - mu) / sd
    # One GT term per non-reference fraction, sharing one attribution bit.
    terms, owners = [], []
    for j in range(x.shape[1]):
        if np.ptp(x[:, j]) < 1e-12:
            continue
        term = l(j, lam=0.) if j < 3 else s(j, n_splines=6, spline_order=3, lam=1.)
        terms.append(term)
        owners.extend([1 << max(0, j-2)] * term.n_coefs)
    owners = np.array(owners + [0])
    basis = TermList(*terms, Intercept())
    basis.compile(z)
    B = basis.build_columns(z).toarray()
    P = basis.build_penalties().toarray()
    gram, rhs = B.T @ B, B.T @ y
    ridge = np.sqrt(np.finfo(float).eps)
    n = len(y)
    sst = np.sum((y - y.mean())**2)

    def fit(mask, penalty, tune=False):
        cols = np.flatnonzero((owners & mask) == owners)
        selection = np.ix_(cols, cols)
        system = gram[selection] + penalty * P[selection] + ridge * np.eye(len(cols))
        chol = cho_factor(system, lower=True)
        beta = cho_solve(chol, rhs[cols])
        design = B[:, cols]
        sse = np.sum((y - design @ beta)**2)
        if not tune:
            return 1 - sse / sst
        df = np.sum(design * cho_solve(chol, design.T).T)
        gcv = n*sse/(n - 1.4*df)**2 if n > 1.4*df else np.inf
        return gcv, penalty, beta

    k = len(PREDICTORS)
    full = (1 << k) - 1
    if lam is None:
        _, lam, beta = min(fit(full, v, True) for v in [.03, .1, .3, 1., 3., 10., 30.])
        if test is not None:
            return basis.build_columns((test - mu) / sd) @ beta
    score = np.array([0.] + [fit(mask, lam) for mask in range(1, full+1)])
    metrics = []
    for j in range(k):
        bit = 1 << j
        shapley = sum((score[m | bit] - score[m]) / (k * comb(k-1, m.bit_count()))
                      for m in range(full) if not m & bit)
        metrics.append([score[bit], shapley, score[full] - score[full ^ bit]])
    return np.array(metrics).T, score[full], lam


def cross_validate(group):
    y = group[:, -1]
    scores = []
    for seed in range(SEED, SEED+3):
        prediction = np.empty(len(group))
        for train, test in KFold(10, shuffle=True, random_state=seed).split(group):
            prediction[test] = gam(group[train], test=group[test, :-1])
        scores.append(1 - np.sum((y-prediction)**2) / np.sum((y-y.mean())**2))
    return np.mean(scores)


def analyse():
    data = load_segments()
    labels, gt = partition(data)
    samples = summaries(data, labels, gt, BOOTSTRAPS)
    group, _ = next(samples)
    metrics, training, lam = gam(group)
    cv = cross_validate(group)
    draws = [gam(sample, lam)[0] for sample, _ in samples]
    if len(draws) < .95 * BOOTSTRAPS:
        raise ValueError("Insufficient bootstrap support")
    lower, upper = np.quantile(draws, [.025, .975], axis=0)
    rows = []
    for i, (metric, _, _) in enumerate(PANELS):
        for name in COLOURS:
            j = PREDICTORS.index(name)
            value = metrics[i, j]
            share = 100 * value / training if metric == "shapley_r2" else np.nan
            rows.append((metric, name, value, lower[i, j], upper[i, j], share))
    columns = ["metric", "predictor", "value", "lower", "upper", "share_percent"]
    return pd.DataFrame(rows, columns=columns), training, cv


def draw_panel(ax, rows, index, title, xlabel):
    target = max(rows.value.max(), rows.upper.max()) / (.72 if index == 1 else .84)
    ideal = target / 5
    steps = np.array([1., 2., 2.5, 5., 10.]) * 10 ** np.floor(np.log10(ideal))
    step = steps[np.argmin(abs(np.log(steps / ideal)))]
    limit = np.ceil(target / (step / 2)) * (step / 2)

    n_background = rows.predictor.isin(["Slope", "GT"]).sum()
    positions = np.arange(len(rows), dtype=float)
    positions[n_background:] += 1.25
    for start, count, label, shade in [(0., n_background, "Background variables", "#F3F4F6"),
                                       (n_background+1.25, len(rows)-n_background, "Change variables", "#F3F8FB")]:
        ax.axhspan(start-1.15, start+count-.5, color=shade, linewidth=0, zorder=-2)
        ax.text(.012, start-.79, label, transform=ax.get_yaxis_transform(), color="#53616D",
                fontweight="bold", fontsize=9.5, ha="left", va="center")
    for y, row in zip(positions, rows.itertuples(index=False)):
        ax.barh(y, row.value, height=.55, color=COLOURS[row.predictor],
                edgecolor="black", linewidth=.8, zorder=2)
        ax.hlines(y, row.lower, row.upper, color="black", lw=1.05, zorder=3)
        ax.vlines([row.lower, row.upper], y-.10, y+.10, color="black", lw=1.05, zorder=3)
        label = f"{row.value:.3f}"
        if index == 1:
            label += f" ({row.share_percent:.1f}%)"
        ax.text(max(row.upper, row.value) + .014 * limit, y, label, va="center", fontsize=11)
    ax.set(xlim=(0, limit), ylim=(positions[-1]+.55, -1.3))
    ax.set_yticks(positions, rows.predictor.replace("SLA", "Sea-level trend"), fontsize=11.5)
    ax.set_xticks(np.arange(0., limit + step * 1e-6, step))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel(xlabel, fontsize=12, labelpad=5)
    ax.set_title(title, loc="left", fontsize=13, pad=8)
    ax.text(-.09, 1.05, "abc"[index], transform=ax.transAxes, fontsize=15,
            fontweight="bold", ha="left", va="bottom")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#D9D9D9", linewidth=.65, alpha=.7)


def main():
    with threadpool_limits(limits=2):
        data, training, cv = analyse()
    font = FontProperties(family=["Arial", "DejaVu Sans"]).get_name()
    plt.rcParams.update({"font.family": [font, "DejaVu Sans"], "font.size": 10, "axes.linewidth": .8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.major.width": .9, "ytick.major.width": .9,
                         "xtick.major.size": 4., "ytick.major.size": 4., "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": font,
                         "mathtext.it": font+":italic", "mathtext.bf": font+":bold"})
    fig = plt.figure(figsize=(10., 10.4))
    grid = fig.add_gridspec(3, 1, left=.145, right=.975, top=.895, bottom=.075, hspace=.70)
    heading = f"Full-model $R^2$ = {training:.3f}     Group CV $R^2$ = {cv:.3f}"
    fig.text(.145, .96, heading, fontsize=13, ha="left", va="center")
    for i, (metric, title, xlabel) in enumerate(PANELS):
        draw_panel(fig.add_subplot(grid[i, 0]), data.loc[data.metric.eq(metric)], i, title, xlabel)
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "ed13_ssc_change_drivers.pdf", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
