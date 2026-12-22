from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata


ROOT = Path(__file__).resolve().parent
GREY, BLUE, RED = "#B8B8B8", "#3876B6", "#BA3542"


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


def seasonal_trend(q):
    """Seasonal Sen slope per decade and two-sided seasonal Mann–Kendall p."""
    a = q.reshape(-1, 20, 4).transpose(0, 2, 1)
    i, j = np.triu_indices(20, 1)
    time = YEARS.reshape(20, 4).T
    delta = a[:, :, j] - a[:, :, i]
    slopes = delta / (time[:, j] - time[:, i])
    sen = 10 * np.nanmedian(slopes.reshape(len(a), -1), axis=1)
    signs = np.nan_to_num(np.sign(delta))
    score = signs.sum(axis=(1, 2))
    n = np.isfinite(a).sum(axis=2)
    ranks = rankdata(np.where(np.isnan(a), np.inf, a), axis=2)
    ranks = np.where(np.isfinite(a), ranks, (n[:, :, None] + 1) / 2)
    # Hirsch–Slack cross-season covariance. Missing values enter only as midranks.
    cov = (signs @ signs.transpose(0, 2, 1) + 4 * (ranks @ ranks.transpose(0, 2, 1))
           - 20 * (n[:, :, None] + 1) * (n[:, None, :] + 1)) / 3
    ordered = np.sort(a, axis=2).ravel()
    start = np.r_[True, ordered[1:] != ordered[:-1]]
    start[::20] = True
    pos = np.flatnonzero(start)
    t = np.diff(np.r_[pos, len(ordered)])
    ties = np.bincount(pos // 20, t * (t - 1) * (2 * t + 5)).reshape(n.shape)
    diag = np.arange(4)
    cov[:, diag, diag] = (n * (n - 1) * (2 * n + 5) - ties) / 18
    var = cov.sum(axis=(1, 2))
    tol = 1e-10 * np.maximum(1, np.abs(cov).max(axis=(1, 2)))
    invalid = (var < -tol) | ((var <= 0) & (score != 0)) | (np.linalg.eigvalsh(cov)[:, 0] < -tol)
    z = np.divide(score - np.sign(score), np.sqrt(np.maximum(var, 0)),
                  out=np.zeros_like(score), where=var > 0)
    p = 2 * norm.sf(np.abs(z))
    p[invalid] = np.nan
    return sen, p


def trends():
    result = []
    for part in pd.read_csv(ROOT / "data/ssc_change.csv", index_col="segment_id",
                            usecols=["segment_id", *QUARTERS],
                            chunksize=4096, float_precision="round_trip"):
        q = part[QUARTERS].to_numpy(float)
        keep = eligible(np.isfinite(q))
        if keep.any():
            slopes, p = seasonal_trend(q[keep])
            result.append(pd.DataFrame({"ssc_trend": slopes, "ssc_trend_p": p}, index=part.index[keep]))
    return pd.concat(result)


def main():
    data = trends()
    slopes = data.ssc_trend.to_numpy()
    significant = data.ssc_trend_p.to_numpy() < 0.05
    decreases = slopes[significant & (slopes < 0)]
    increases = slopes[significant & (slopes > 0)]
    n_sig = int(significant.sum())

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 10, "axes.linewidth": 0.8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "pdf.fonttype": 42})
    fig, (hist, ecdf) = plt.subplots(1, 2, figsize=(8.6, 3.9))
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.29, top=0.95, wspace=0.3)
    edges = np.arange(-10, 10.0001, 0.25)
    for values, colour in [(slopes, GREY), (decreases, BLUE), (increases, RED)]:
        counts, _ = np.histogram(values, edges)
        hist.stairs(100 * counts / len(values), edges, color=colour, linewidth=2.2)
        ecdf.plot(np.sort(values), 100 * np.arange(1, len(values) + 1) / len(values),
                  color=colour, linewidth=2.2)

    hist.set(xlim=(-10, 10), ylim=(0, 17), xticks=[-10, -5, 0, 5, 10],
             yticks=[0, 4, 8, 12, 16], ylabel="Segments within each group (%)")
    ecdf.set_xscale("symlog", linthresh=1)
    ecdf.set(xlim=(-400, 250), ylim=(0, 100), yticks=[0, 25, 50, 75, 100],
             ylabel="Cumulative segments (%)")
    ecdf.set_xticks([-100, -10, 0, 10, 100], ["−100", "−10", "0", "10", "100"])
    for ax, letter in [(hist, "a"), (ecdf, "b")]:
        ax.text(-0.14, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=12)
        ax.set_xlabel(r"SSC trend (mg L$^{-1}$ decade$^{-1}$)")
        ax.tick_params(which="both", direction="out")
        ax.grid(axis="y", color=".92", linewidth=0.5)

    handles = [Line2D([], [], color=GREY, linewidth=2.2), Line2D([], [], linestyle="none", marker="none"),
               Line2D([], [], color=BLUE, linewidth=2.2), Line2D([], [], color=RED, linewidth=2.2)]
    labels = [f"All eligible\nn = {len(slopes):,}",
              f"Significant ($p$ < 0.05)\nn = {n_sig:,}\n{100 * n_sig / len(slopes):.2f}% of all",
              f"Significant decrease\nn = {len(decreases):,}\n{100 * len(decreases) / n_sig:.2f}% of significant",
              f"Significant increase\nn = {len(increases):,}\n{100 * len(increases) / n_sig:.2f}% of significant"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0),
               ncol=4, fontsize=8, handlelength=2, columnspacing=1.5)
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "ed8_ssc_trends.pdf", dpi=320, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
