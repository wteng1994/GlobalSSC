import os
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import comb
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import offset_copy
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from pygam.utils import b_spline_basis
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.sparse import csr_matrix, hstack
from scipy.spatial import cKDTree
from pyproj import Geod


ROOT = Path(__file__).resolve().parent
COLOURS = {"Geomorphic setting": "#975719", "Coastal morphology": "#E77814",
           "Climatic proxies": "#2A9D8F", "Human proxies": "#CC79A7",
           "Wave–tide hydrodynamics": "#0072B2", "River influence": "#56B4E9"}
PANELS = [
    ("single_group_CV_R2", "Spatial CV · Single-group models", "Single-group CV $R^2$"),
    ("cv_gain_shapley", "Spatial CV · Shapley", "Allocated CV $R^2$ gain"),
    ("drop_one_CV_R2", "Spatial CV · Drop-one", "Drop in spatial CV $R^2$"),
]


GROUPS = {
    "River influence": ["river_influence_class", "river_outflow_density"],
    "Geomorphic setting": ["geomorphic_setting"],
    "Coastal morphology": ["bs_copdem", "coastal_slope", "ns"],
    "Wave–tide hydrodynamics": ["wave_height_m", "swell_height_m", "wind_wave_height_m",
                                "wave_period_s", "tidal_range_m"],
    "Climatic proxies": ["sea_level_mm_yr", "sst_k", "precipitation_m"],
    "Human proxies": ["population", "gdp_ppp_usd2017_2015"],
}
CATEGORIES = ["river_influence_class", "geomorphic_setting"]
FULL = (1 << len(GROUPS)) - 1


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


def era5_means(segments, grid):
    names = ["wave_height_m", "swell_height_m", "wind_wave_height_m", "wave_period_s",
             "sst_k", "precipitation_m"]
    fields = np.stack([grid[name][:] for name in names], axis=-1)
    r, c = np.nonzero(np.isfinite(fields).any(axis=2))
    lon, lat = segments[["longitude", "latitude"]].to_numpy().T
    matrix, ids = nearby(lon, lat, grid["longitude"][:][c], grid["latitude"][:][r])
    means = radius_mean(matrix, fields[r[ids], c[ids]])
    return pd.DataFrame(means, columns=names), matrix.astype(bool)


def load_data():
    cols = ["longitude", "latitude", "ssc_mg_l", "coastal_slope", "river_outflow_density",
            "bs_copdem", "ns", "tidal_range_m", "population", "gdp_ppp_usd2017_2015", "footprint_id"]
    data = pd.read_csv(ROOT / "data/long_term_ssc.csv", index_col="segment_id",
                       usecols=["segment_id", *cols, *CATEGORIES], float_precision="round_trip")
    slopes = GROUPS["Coastal morphology"]
    artifact = data.geomorphic_setting.eq("Rocky") & data.bs_copdem.between(.03401 - 1e-5, .03401 + 1e-5)
    data[slopes] = np.log10(data[slopes].where(data[slopes] > 0))
    use = data.geomorphic_setting.isin(["Muddy", "Sandy", "Rocky"]) & data.ssc_mg_l.gt(.0001)
    data = data[use & ~artifact & data[slopes].notna().any(axis=1)].copy()
    if len(data) != 768493 or not data.index.is_unique:
        raise ValueError("Unexpected long-term SSC cohort")

    with Dataset(ROOT / "data/environment.nc") as ds:
        ds.set_auto_mask(False)
        fields, era_cells = era5_means(data, ds["era5"])
        data[fields.columns] = fields.to_numpy()
        sea = ds["sea_level"]
        trend = sea_level_trend(sea["sla_mm"][:])
        footprint = data.footprint_id.to_numpy()
        if footprint.min() < 0 or footprint.max() >= len(trend):
            raise ValueError("Invalid sea-level footprint")
        data["sea_level_mm_yr"] = trend[footprint]
        cells, start = sea["source_cell"][:], sea["source_start"][:]
        sea_cells = csr_matrix((np.ones(len(cells), bool), cells, start))
        sea_cells = sea_cells.multiply(np.isfinite(trend)[:, None]).tocsr()
        sea_cells.eliminate_zeros()
    return data, hstack([era_cells, sea_cells[footprint]], format="csr")


def spatial_folds(data, incidence):
    x = np.floor((data.longitude + 180) % 360).astype(int)
    y = np.floor(data.latitude + 90).clip(upper=179).astype(int)
    labels, block = np.unique(x.astype(str) + "_" + y.astype(str), return_inverse=True)

    def split(rows, n, prefix=""):
        assignment = [int(sha256((prefix + tag).encode()).hexdigest()[:8], 16) % n for tag in labels]
        fold = np.asarray(assignment)[block[rows]]
        for k in range(n):
            test = rows[fold == k]
            # Exclude training rows sharing any ERA5 or altimetry cell with the test set.
            held = incidence[test].sum(axis=0).A1 > 0
            overlap = incidence @ held
            train = rows[(fold != k) & ~overlap[rows]]
            yield train, test

    rows = np.arange(len(data))
    outer = list(split(rows, 5))
    inner = [list(split(train, 3, "17:")) for train, _ in outer + [(rows, None)]]
    return block, outer, inner


class Model:
    def __init__(self, data):
        self.y = np.log10(data.ssc_mg_l.to_numpy())
        self.dummies = pd.get_dummies(data[CATEGORIES], drop_first=True, dtype=float).to_numpy()
        self.owners = np.repeat([0, 1], data[CATEGORIES].nunique().values - 1)
        self.numeric = []
        for j, names in enumerate(GROUPS.values()):
            for name in names:
                if name not in CATEGORIES:
                    values, codes = np.unique(data[name], return_inverse=True)
                    self.numeric.append((j, values, codes.astype(np.int32)))

    def matrices(self, train, test, k, weights):
        train = train[weights[train] > 0]
        test = test[weights[test] > 0]
        keep = np.ptp(self.dummies[train], axis=0) > 0
        owners = [-1, *self.owners[keep]]
        bases = []
        for j, levels, codes in self.numeric:
            # Frequency-weighted median, scale and spline knots use only the training rows.
            freq = np.bincount(codes[train], weights=weights[train], minlength=len(levels))
            finite = np.isfinite(levels)
            cum = np.cumsum(freq[finite])
            n = int(cum[-1])
            middle = np.searchsorted(cum, [(n - 1) // 2, n // 2], side="right")
            x = np.where(finite, levels, levels[finite][middle].mean())
            mu = np.average(x, weights=freq)
            sigma = np.sqrt(np.average((x - mu)**2, weights=freq))
            z = (x - mu) / (sigma if sigma > 1e-12 else 1.)
            edges = [z[freq > 0].min(), z[freq > 0].max()]
            if edges[0] == edges[1]:
                continue
            basis = b_spline_basis(z, edges, n_splines=k, spline_order=3, sparse=False, periodic=False)
            bases.append((basis, codes))
            owners.extend([j] * k)

        def moments(rows):
            p = len(owners)
            gram = np.zeros((p, p))
            rhs = np.zeros(p)
            for start in range(0, len(rows), 8192):
                ix = rows[start:start + 8192]
                w = weights[ix]
                design = np.column_stack([np.ones(len(ix)), self.dummies[ix][:, keep],
                                          *(b[c[ix]] for b, c in bases)])
                gram += design.T @ (w[:, None] * design)
                rhs += design.T @ (w * self.y[ix])
            return gram, rhs, weights[rows] @ (self.y[rows]**2)

        diff = np.diff(np.eye(k), 2, axis=0)
        penalty = block_diag(np.zeros((1 + keep.sum(),) * 2), *[diff.T @ diff] * len(bases))
        training = moments(train)
        return training, moments(test) if len(test) else training, np.array(owners), penalty


def loss(bank, lam, mask=FULL):
    (gram, rhs, _), (check, target, yy), owners, penalty = bank
    use = (owners < 0) | (((1 << np.maximum(owners, 0)) & mask) != 0)
    ix = np.ix_(use, use)
    if mask:
        matrix = gram[ix] + lam * penalty[ix] + np.sqrt(np.finfo(float).eps) * np.eye(use.sum())
        beta = cho_solve(cho_factor(matrix, lower=True), rhs[use])
    else:
        beta = rhs[:1] / gram[0, 0]
    return yy - 2 * beta @ target[use] + beta @ check[ix] @ beta


def tune(model, folds, weights):
    banks = {k: [model.matrices(tr, te, k, weights) for tr, te in folds] for k in (6, 10, 15)}
    scores = {}
    grid = [10.**i for i in range(-3, 7)]
    for _ in range(3):
        for k, parts in banks.items():
            for lam in grid:
                scores[k, lam] = sum(loss(part, lam) for part in parts)
        k, lam = min(scores, key=lambda pair: (scores[pair], pair[0], -pair[1]))
        tested = [v for _, v in scores]
        if lam == min(tested):
            grid = [lam/100, lam/10]
        elif lam == max(tested):
            grid = [lam*10, lam*100]
        else:
            break
    return k, lam


def cv_scores(model, folds, settings, weights):
    sse = np.zeros(FULL + 1)
    for (train, test), (k, lam) in zip(folds, settings):
        bank = model.matrices(train, test, k, weights)
        sse += [loss(bank, lam, mask) for mask in range(FULL + 1)]
    mean = np.average(model.y, weights=weights)
    return 1 - sse / (weights @ ((model.y - mean)**2))


def attribution(scores):
    n = len(GROUPS)
    rows = []
    for j in range(n):
        bit = 1 << j
        phi = sum((scores[m | bit] - scores[m]) / (n * comb(n - 1, m.bit_count()))
                  for m in range(FULL + 1) if not m & bit)
        rows.append([scores[bit], phi, scores[-1] - scores[FULL ^ bit]])
    return np.array(rows).T


def analyse(workers=3, draws=100):
    data, incidence = load_data()
    block, outer, inner = spatial_folds(data, incidence)
    model = Model(data)
    del data, incidence
    ones = np.ones(len(block))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        selected = list(pool.map(lambda folds: tune(model, folds, ones), inner))
        k, lam = selected[-1]
        bank = model.matrices(np.arange(len(block)), np.array([], int), k, ones)
        training = 1 - loss(bank, lam) / np.sum((model.y - model.y.mean())**2)
        scores = cv_scores(model, outer, selected[:-1], ones)
        point = attribution(scores)

        # Resample whole 1° blocks. Folds, exclusion sets and tuning remain fixed.
        rng = np.random.default_rng(20261022)
        n = block.max() + 1
        frequencies = rng.multinomial(n, np.full(n, 1/n), size=draws)

        def bootstrap(count):
            return attribution(cv_scores(model, outer, selected[:-1], count[block]))

        samples = list(pool.map(bootstrap, frequencies))
    lo, hi = np.quantile(samples, [.025, .975], axis=0)
    result = []
    for i, (metric, _, _) in enumerate(PANELS):
        for j, name in enumerate(GROUPS):
            share = 100 * point[i, j] / (scores[-1] - scores[0]) if i == 1 else np.nan
            result.append([metric, name, point[i, j], lo[i, j], hi[i, j], share])
    result += [["training_r2", "Full model", training], ["spatial_cv_r2", "Full model", scores[-1]]]
    return pd.DataFrame(result, columns=["metric", "predictor", "value", "lower", "upper", "share_percent"])


def draw_panel(ax, rows, index, title, xlabel):
    target = max(rows.value.max(), rows.upper.max()) / (.76 if index == 1 else .84)
    ideal = target / 5
    steps = np.array([1., 2., 2.5, 5., 10.]) * 10 ** np.floor(np.log10(ideal))
    step = steps[np.argmin(abs(np.log(steps / ideal)))]
    limit = np.ceil(target / (step / 2)) * (step / 2)
    for y, row in enumerate(rows.itertuples(index=False)):
        ax.barh(y, row.value, height=.55, color=COLOURS[row.predictor],
                edgecolor="black", linewidth=.8, zorder=2)
        ax.hlines(y, row.lower, row.upper, color="black", lw=1.05, zorder=3)
        ax.vlines([row.lower, row.upper], y-.10, y+.10, color="black", lw=1.05, zorder=3)
        label = f"{row.value:.3f}"
        if index == 1:
            label += f" ({row.share_percent:.1f}%)"
        ax.text(max(row.upper, row.value) + .014 * limit, y, label, va="center", fontsize=11)
    ax.set(xlim=(0, limit), ylim=(len(rows)-.45, -.55))
    ax.set_yticks(range(len(rows)), rows.predictor, fontsize=11.5)
    for label in ax.get_yticklabels():
        label.set_transform(offset_copy(label.get_transform(), fig=ax.figure,
                                        y=label.get_fontsize()/64, units="points"))
    ax.set_xticks(np.arange(0., limit + step * 1e-6, step))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel(xlabel, fontsize=12, labelpad=5)
    ax.set_title(title, loc="left", fontsize=13, pad=8)
    ax.text(-.055, 1.05, "abc"[index], transform=ax.transAxes, fontsize=15,
            fontweight="bold", ha="left", va="bottom")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#D9D9D9", linewidth=.65, alpha=.7)


def main():
    data = analyse()
    scores = data.loc[data.predictor.eq("Full model")].set_index("metric").value
    font = FontProperties(family=["Arial", "DejaVu Sans"]).get_name()
    plt.rcParams.update({"font.family": font, "font.size": 14, "axes.linewidth": .9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.major.width": .9, "ytick.major.width": .9,
                         "xtick.major.size": 4., "ytick.major.size": 4., "pdf.fonttype": 42,
                         "mathtext.fontset": "custom", "mathtext.rm": font, "mathtext.sf": font,
                         "mathtext.it": font+":italic", "mathtext.bf": font+":bold",
                         "mathtext.fallback": "stix"})
    fig, axes = plt.subplots(3, 1, figsize=(12., 8.25))
    fig.subplots_adjust(left=.265, right=.985, top=.895, bottom=.075, hspace=.65)
    heading = f"Full-model $R^2$ = {scores.training_r2:.3f}     Spatial CV $R^2$ = {scores.spatial_cv_r2:.3f}"
    fig.text(.265, .961, heading, fontsize=13, ha="left", va="center")
    for i, (metric, title, xlabel) in enumerate(PANELS):
        rows = data.loc[data.metric.eq(metric)].set_index("predictor").loc[list(COLOURS)].reset_index()
        draw_panel(axes[i], rows, i, title, xlabel)
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "ed7_long_term_ssc_drivers.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
