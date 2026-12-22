from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cmocean.cm import turbid
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from scipy.stats import kruskal


ROOT = Path(__file__).resolve().parent
COLOURS = {"Rocky": turbid(0.15), "Sandy": turbid(0.45), "Muddy": turbid(0.75)}


def effect_size(samples):
    k = len(samples)
    return (kruskal(*samples).statistic - k + 1) / (sum(map(len, samples)) - k)


def distributions(ax, labels, samples, colours):
    for name, sample, colour in zip(labels, samples, colours):
        values, counts = np.unique(sample, return_counts=True)
        ax.plot(values, counts.cumsum() / len(sample), color=colour, lw=1.4, label=name)
    ax.set_xscale("log")
    ax.set(xlabel="SSC (mg L⁻¹)", ylabel="ECDF", ylim=(-.05, 1.05))
    ax.set_xticks([1, 10, 100])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.tick_params(which="both", direction="in", pad=2.5)
    ax.text(.03, .975, f"ε² = {effect_size(samples):.2f}", va="top", fontsize=9, transform=ax.transAxes)


def main():
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42,
                         "axes.labelsize": 10, "axes.linewidth": .77, "axes.labelpad": 2.8})
    data = pd.read_csv(ROOT / "data/long_term_ssc.csv",
                       usecols=["geomorphic_setting", "ssc_mg_l"])
    data = data.loc[data.geomorphic_setting.isin(COLOURS)]
    groups = data.groupby("geomorphic_setting").ssc_mg_l
    labels = ["Muddy", "Sandy", "Rocky"]
    samples = [groups.get_group(name).dropna().to_numpy() for name in labels]
    colours = [COLOURS[name] for name in labels]
    fig, ax = plt.subplots(figsize=(4.3, 3.9))
    fig.subplots_adjust(left=.14, right=.98, bottom=.145, top=.937)
    distributions(ax, labels, samples, colours)
    medians = np.array([np.median(sample) for sample in samples])
    ax.hlines(.5, ax.get_xlim()[0], medians.max(), color="black", lw=.8, ls=(0, (3, 3)))
    for median, colour in zip(medians, colours):
        ax.vlines(median, 0, .5, color=colour, ls=(0, (3, 3)), lw=.85)
        ax.scatter(median, 0, marker="v", s=29, color=colour, edgecolor="black", lw=.55, zorder=3)
        ax.annotate(f"{median:.0f}", (median, 0), xytext=(5, 0), textcoords="offset points",
                    va="center", color=colour)
    ax.set_xlim(.54, 710)
    ax.legend(loc="lower right", frameon=False, labelspacing=.5, handlelength=2.5, fontsize=9)
    ax.text(-.05, 1.025, "d", transform=ax.transAxes, weight="bold", fontsize=11, va="bottom")
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "fig1_ssc_distribution.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
