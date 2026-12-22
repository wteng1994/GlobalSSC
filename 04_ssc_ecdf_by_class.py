from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cmocean.cm import turbid
from matplotlib.colors import Normalize
from matplotlib.ticker import ScalarFormatter
import numpy as np
import pandas as pd
from scipy.stats import kruskal


ROOT = Path(__file__).resolve().parent


ENVIRONMENT = {
    "erodibility_class": ("Erodibility", ["High", "Medium", "Low"]),
    "shore_slope_class": ("Coastal slope", ["flat", "sloping", "steeply sloping", "vertical"]),
    "sinuosity_class": ("Sinuosity", ["highly sinuous", "sinuous", "straight"]),
    "tidal_class": ("Tidal range", ["Macrotidal marshes", "Mesotidal", "Microtidal"]),
    "wave_energy_class": ("Wave energy", ["low wave energy", "moderate wave energy",
                                         "moderately high wave energy", "quiescent",
                                         "very low wave energy"]),
    "river_influence_class": ("River influence class", ["high river discharge", "moderate river discharge",
                                                 "low river discharge"]),
}


def effect_size(samples):
    k = len(samples)
    return (kruskal(*samples).statistic - k + 1) / (sum(map(len, samples)) - k)


def distributions(ax, labels, samples, colours):
    for name, sample, colour in zip(labels, samples, colours):
        values, counts = np.unique(sample, return_counts=True)
        ax.plot(values, counts.cumsum() / len(sample), color=colour, lw=1.85, label=name)
    ax.set_xscale("log")
    ax.set(xlabel="SSC (mg L⁻¹)", ylabel="ECDF", ylim=(-.05, 1.05))
    ax.set_xticks([1, 10, 100])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.tick_params(which="both", direction="in", pad=2.5)
    ax.text(.03, .975, f"ε² = {effect_size(samples):.2f}", va="top", fontsize=10.8, transform=ax.transAxes)


def environmental_panels(data, output):
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 9.7))
    fig.subplots_adjust(left=.077, right=.99, bottom=.057, top=.975, wspace=.195, hspace=.255)
    for ax, letter, (column, (title, labels)) in zip(axes.flat, "abcdef", ENVIRONMENT.items()):
        groups = data.groupby(column).ssc_mg_l
        samples = [groups.get_group(label).dropna().to_numpy() for label in labels]
        medians = [np.median(sample) for sample in samples]
        norm = Normalize(min(medians), max(medians))
        names = [s.replace(" wave energy", "").replace(" river discharge", "").replace(" marshes", "")
                 for s in labels]
        distributions(ax, names, samples, turbid(norm(medians)))
        ax.tick_params(which="major", length=4.2, labelsize=10.2)
        ax.xaxis.label.set_size(11.6)
        ax.yaxis.label.set_size(11.6)
        ax.text(-.02, 1.025, letter, va="bottom", weight="bold", fontsize=11, transform=ax.transAxes)
        ax.legend(title=title, loc="lower right", frameon=False, fontsize=9.6, title_fontsize=9.7,
                  borderaxespad=.25, handlelength=2, labelspacing=.33)
    fig.savefig(output / "ed2_ssc_distributions.pdf")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42,
                         "axes.labelsize": 10, "axes.linewidth": .77, "axes.labelpad": 2.8})
    data = pd.read_csv(ROOT / "data/long_term_ssc.csv",
                       usecols=["geomorphic_setting", "ssc_mg_l", *ENVIRONMENT])
    data = data.loc[data.geomorphic_setting.isin(["Muddy", "Sandy", "Rocky"])]
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    environmental_panels(data, output)


if __name__ == "__main__":
    main()
