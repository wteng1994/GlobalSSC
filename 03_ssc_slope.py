from hashlib import file_digest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, LogLocator
from scipy.optimize import curve_fit
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parent
TYPES = {"Sandy": ("^", "#ad7c3d"), "Muddy": ("D", "#634635"), "Rocky": ("o", "#d5c976")}
BANDS = {"All": ("#e3f2fb", "#a0cae5"), "Sandy": ("#f3ebe2", "#decab0"),
         "Muddy": ("#e0d7d0", "#b19f94"), "Rocky": ("#f9f7eb", "#eee9c7")}


def slope_bins(data, number, minimum, by_setting=False):
    slope = np.log10(data.coastal_slope)
    edges = np.linspace(slope.min(), slope.max(), number + 1)
    centers = 10 ** ((edges[:-1] + edges[1:]) / 2)
    groups = data.assign(bin=np.searchsorted(edges, slope, side="right") - 1)
    groups = groups[groups.bin < number]
    keys = ["geomorphic_setting", "bin"] if by_setting else ["bin"]
    bins = groups.groupby(keys, observed=True)
    summary = bins.ssc_mg_l.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
    summary.columns = ["p10", "p25", "p50", "p75", "p90"]
    summary["wave"] = bins.wave_height_m.median()
    summary["count"] = bins.size()
    if not by_setting:
        types = groups[groups.geomorphic_setting.isin(TYPES)]
        frequencies = pd.crosstab(types.bin, types.geomorphic_setting)
        summary["dominant"] = frequencies.idxmax(axis=1)
    summary["slope"] = centers[summary.index.get_level_values("bin")]
    return summary[summary["count"] >= minimum]


def logistic(x, low, span, center, width):
    return low + span / (1 + np.exp(np.clip((x - center) / width, -700, 700)))


def main():
    columns = ["geomorphic_setting", "ssc_mg_l", "coastal_slope", "wave_height_m", "bs_copdem"]
    source = ROOT / "data/long_term_ssc.csv"
    data = pd.read_csv(source, usecols=columns, float_precision="round_trip")
    n_total = len(data)
    with source.open("rb") as stream:
        original = file_digest(stream, "sha256").hexdigest() == (
            "d6c8efa2fd1b93cbdc92bfa42d25e1548ce3567b5451246efaf2cf4b5747ebb6"
        )
    artifact = data.geomorphic_setting.eq("Rocky") & data.bs_copdem.between(.03401 - 1e-5, .03401 + 1e-5)
    data = data[~artifact & (data.coastal_slope > 0) & (data.ssc_mg_l > 0)]
    overall = slope_bins(data, 60, 100)
    separate = slope_bins(data, 40, 5, by_setting=True).loc[list(TYPES)]
    wave_size = Normalize(separate.wave.min(), separate.wave.max())
    wave_color = Normalize(overall.wave.min(), overall.wave.max())
    wave_examples = separate.wave.quantile([0.1, 0.5, 0.9]).to_numpy()

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 10, "mathtext.fontset": "custom", "mathtext.rm": "sans",
                         "mathtext.it": "sans:italic", "axes.linewidth": .72, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.428), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.999, top=.970, bottom=.0825, wspace=.075, hspace=.11)
    for ax, panel, name in zip(axes.flat, "abcd", ["All", *TYPES]):
        pooled = name == "All"
        d = overall if pooled else separate.loc[name]
        light, dark = BANDS[name]
        ax.fill_between(d.slope, d.p10, d.p90, step="mid", color=light, lw=0)
        ax.fill_between(d.slope, d.p25, d.p75, step="mid", color=dark, lw=0)
        ax.set(xscale="log", yscale="log", xlim=(2.3e-5, 3.21), ylim=(2, 280))
        ax.set_xticks([.0001, .001, .01, .1, 1])
        ax.set_yticks([10, 100])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
        for text in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
            text.set_fontfamily(["Times New Roman", "DejaVu Serif"])
            text.set_fontsize(12)
        ax.tick_params(which="both", direction="in", top=True, right=True, width=.70)
        ax.tick_params(which="major", length=6, pad=3)
        ax.tick_params(which="minor", length=3.5)
        ax.text(-.018 if name in ("Sandy", "Rocky") else -.029, 1.011, panel, transform=ax.transAxes, weight="bold", fontsize=12, va="bottom")
        x = np.log10(d.slope.to_numpy())
        y = np.log10(d.p50.to_numpy())
        if pooled:
            for category, (marker, _) in TYPES.items():
                part = d[d.dominant == category]
                ax.scatter(part.slope, part.p50, c=part.wave, cmap="Blues", norm=wave_color,
                           s=63 * (.65 if category == "Muddy" else 1), marker=marker,
                           edgecolor="#282828", linewidth=.6, zorder=3, alpha=.9)
            q10, q90 = np.percentile(y, [10, 90])
            width = np.diff(np.percentile(x, [10, 90])).item() / 4
            params, _ = curve_fit(logistic, x, y, p0=(q10, max(q90 - q10, .1), np.median(x), width),
                                  bounds=([-np.inf, 0, x.min(), .001], [np.inf, np.inf, x.max(), np.inf]))
            grid = np.linspace(x.min(), x.max(), 400)
            ax.plot(10**grid, 10**logistic(grid, *params), "k--", lw=1, zorder=4)
            r2 = 1 - np.sum((y - logistic(x, *params))**2) / np.sum((y - y.mean())**2)
            manuscript_p = "$p$ < 0.001\n" if original else ""
            ax.text(.029, .978, f"$R^2$ = {r2:.2f}\n{manuscript_p}$n$ = {n_total:,}",
                    transform=ax.transAxes, va="top", fontsize=9.55, linespacing=1.12)
            keys = [Line2D([], [], linestyle="none", marker=TYPES[k][0], markerfacecolor="white",
                           markeredgewidth=.75, markeredgecolor="black", markersize=6.8 if k != "Muddy" else 5.8,
                           label=f"{k} coast") for k in ["Muddy", "Sandy", "Rocky"]]
            shapes = ax.legend(handles=keys, loc="upper right", bbox_to_anchor=(.991, .979),
                               handlelength=1, handletextpad=.31, labelspacing=.64, frameon=False)
            ax.add_artist(shapes)
            ax.legend(handles=[Patch(facecolor=light, label="P10–P90"), Patch(facecolor=dark, label="P25–P75")],
                      loc="upper right", bbox_to_anchor=(.994, .718), handlelength=2.55,
                      handletextpad=.53, labelspacing=.34, handleheight=.97, frameon=False, fontsize=9.6)
            inset = ax.inset_axes([.039, .052, .064, .201])
            bar = fig.colorbar(plt.cm.ScalarMappable(norm=wave_color, cmap="Blues"), cax=inset,
                               ticks=[.6, .9, 1.2])
            inset.set_title("$H_s$", fontsize=10, pad=6)
            bar.ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            bar.ax.tick_params(which="both", labelsize=9.5, direction="in", pad=2, width=.6)
            bar.outline.set_linewidth(.65)
        else:
            marker, color = TYPES[name]
            scale = .65 if name == "Muddy" else 1
            def areas(h):
                return (20 + 115 * wave_size(h)) * scale
            ax.scatter(d.slope, d.p50, s=areas(d.wave), marker=marker, color=color,
                       edgecolor="black", linewidth=.8, zorder=3)
            muddy = name == "Muddy"
            ax.text(.98 if muddy else .08, (.925 if name == "Sandy" else .95), f"{name} coast", transform=ax.transAxes, color=color,
                    ha="right" if muddy else "left", va="top", fontsize=10)
            handles = [ax.scatter([], [], s=areas(h), marker=marker, facecolor="white",
                                  edgecolor="black", linewidth=.85) for h in wave_examples]
            corner = {"Muddy": (.020, .022), "Sandy": (.931, .919), "Rocky": (.919, .895)}
            legend = ax.legend(handles, [f"{h:.2f}" for h in wave_examples], frameon=True, fancybox=True,
                               bbox_to_anchor=corner[name],
                               loc="lower left" if muddy else "upper right", borderpad=.32,
                               framealpha=1, edgecolor="black", facecolor="white", labelspacing=.32,
                               handlelength=1, handletextpad=.45,
                               prop={"family": "Arial" if muddy else "Times New Roman", "size": 9.45})
            legend.get_frame().set_linewidth(.39)
            legend.get_frame().set_boxstyle("round,pad=0,rounding_size=0.48")
            hx, hy = {"Muddy": (.135, .247), "Sandy": (.836, .898), "Rocky": (.824, .875)}[name]
            ax.text(hx, hy, "$H_s$",
                    ha="center", va="bottom", transform=ax.transAxes, fontsize=10)
            if name == "Sandy":
                fit = linregress(x, y)
                ax.plot(10**x, 10**(fit.intercept + fit.slope*x), "--", color=color, lw=1, zorder=4)
                p_label = "$p$ < 0.001" if fit.pvalue < .001 else f"$p$ = {fit.pvalue:.3g}"
                ax.text(.047, .051, f"$R^2$ = {fit.rvalue**2:.2f}\n{p_label}", fontsize=9.25,
                        transform=ax.transAxes, linespacing=.95)
    fig.supxlabel("Coastal slope", fontsize=12.6, x=.55, y=.003)
    fig.supylabel("SSC (mg L$^{-1}$)", fontsize=11.5, x=.009, y=.524)
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "fig2_ssc_slope.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
