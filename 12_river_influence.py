from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import ticker
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from netCDF4 import Dataset


ROOT = Path(__file__).resolve().parent
CLASSES = ["low river discharge", "moderate river discharge", "high river discharge"]
LABELS = ["Low river influence", "Moderate river influence", "High river-influenced coast"]
COLOURS = ["#56B4E9", "#2C7FB8", "#D55E00"]
SHAPES = ["o", "^", "D"]


def cell_groups(data, width):
    lon, lat = data.longitude, data.latitude
    inside = (lon.abs() < 180) & (lat.abs() < 90) & (lon % width != 0) & (lat % width != 0)
    data = data.loc[inside].copy()
    data["x"] = width * np.floor(data.longitude / width) + width / 2
    data["y"] = width * np.floor(data.latitude / width) + width / 2
    return data.groupby(["x", "y"])


def draw_coast(ax, coast, linewidth):
    ax.plot(*coast.T, color="black", lw=linewidth, zorder=0)
    ax.set(xlim=(-180, 180), ylim=(-60, 85), xticks=np.arange(-150, 151, 50),
           yticks=np.arange(-60, 81, 20))
    ax.tick_params(direction="out", width=.5, length=2.5, pad=2)


def map_summary(data):
    groups = cell_groups(data.loc[data.river_outflow_density.gt(0)], 1)
    outflow = groups.river_outflow_density.median().rename("outflow")
    counts = groups.river_influence_class.value_counts().unstack(fill_value=0)
    classes = counts.reindex(columns=CLASSES).idxmax(axis=1).rename("river_class")
    return pd.concat([outflow, classes], axis=1).reset_index()


def short_number(value, _=None):
    if value >= 1e6:
        return f"{value/1e6:g}M"
    if value >= 1e3:
        return f"{value/1e3:g}k"
    return f"{value:g}"


def river_map(ax, summary, coast, all_classes):
    draw_coast(ax, coast, .15)
    norm = LogNorm(*np.percentile(summary.outflow, [5, 95]))
    for key, shape in zip(CLASSES, SHAPES):
        rows = summary.loc[summary.river_class == key]
        if rows.empty:
            continue
        weight = .58 if shape == "D" else .29
        area = 6.8 * (.65 if shape == "D" else 1)
        marks = ax.scatter(rows.x, rows.y, c=rows.outflow, s=area, marker=shape,
                           cmap="RdYlBu_r", norm=norm, edgecolor="black", lw=weight, alpha=.88)
    x, y = (.05, .40) if all_classes else (.076, .135)
    ax.text(x+.038, y+.175, "River outflow index", ha="center", va="bottom",
            fontsize=9, transform=ax.transAxes)
    ticks = [v for v in 10.**np.arange(0, 10) if norm.vmin <= v <= norm.vmax]
    bar = ax.figure.colorbar(marks, cax=ax.inset_axes([x, y, .025, .14]), ticks=ticks)
    bar.set_ticklabels([short_number(v) for v in ticks])
    bar.ax.tick_params(length=2, width=.45, pad=2.4, labelsize=8.6)
    bar.minorticks_off()
    bar.outline.set_linewidth(.35)
    if all_classes:
        handles = [Line2D([], [], ls="", marker=m, ms=5, mfc="white", mec="black", mew=.55)
                   for m in SHAPES[::-1]]
        legend = ax.legend(handles, LABELS[::-1], loc="lower left", bbox_to_anchor=(.02, .123),
                           borderaxespad=0, frameon=True, fancybox=True, edgecolor="black",
                           facecolor="white", framealpha=1, labelspacing=.04, borderpad=.23,
                           fontsize=9.15, handlelength=1.1, handletextpad=.42)
        legend.get_frame().set_linewidth(.4)
        ax.text(.149, .257, "River-influence class", ha="center", va="bottom",
                fontsize=9.15, transform=ax.transAxes)


def histogram(ax, data):
    groups = data.groupby("river_influence_class").river_outflow_density
    values = [np.log10(1 + groups.get_group(key)) for key in CLASSES]
    counts = [len(v) for v in values]
    upper = np.ceil(max(v.max() for v in values)*4)/4
    ax.hist(values, bins=np.linspace(0, upper, 51), stacked=True, color=COLOURS,
            edgecolor=".2", lw=.25, label=[f"{s} (n = {n:,})" for s, n in zip(LABELS, counts)])
    raw_ticks = 10.**np.arange(9)
    ax.set_xticks(np.log10(1 + raw_ticks), [short_number(v) for v in raw_ticks])
    ax.set(xlim=(np.log10(2)-.08, upper), xlabel="River outflow index", ylabel="Number of coastal segments")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(short_number))
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.tick_params(axis="y", which="both", direction="in", right=True, width=.55)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper right", frameon=False, labelspacing=.17, borderpad=.1, fontsize=9,
              handlelength=1.6, handletextpad=.5, borderaxespad=.2)
    ax.text(.025, .963, f"Total: n = {sum(counts):,}", fontsize=9.3, va="top", transform=ax.transAxes)
    pie = ax.inset_axes([.708, .143, .245, .63])
    _, _, texts = pie.pie(counts, colors=COLOURS, startangle=110, counterclock=False,
                          autopct="%.1f%%", pctdistance=.58, textprops={"fontsize": 9})
    for t in texts[1:]:
        t.set_color("white")


def main():
    plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "font.size": 9.5,
                         "axes.labelsize": 10.5, "axes.labelpad": 2.3, "axes.linewidth": .57,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "pdf.fonttype": 42})
    data = pd.read_csv(ROOT/"data/long_term_ssc.csv", float_precision="round_trip",
                       usecols=["longitude", "latitude", "river_outflow_density", "river_influence_class"])
    data = data.loc[data.river_outflow_density.ge(0) & data.river_influence_class.isin(CLASSES)]
    summary = map_summary(data)
    with Dataset(ROOT / "data/environment.nc") as ds:
        ds.set_auto_mask(False)
        coast = np.column_stack([ds["coastline/longitude"][:], ds["coastline/latitude"][:]])
    fig, axes = plt.subplots(3, 1, figsize=(7.6, 10.8), height_ratios=(1, 1, .72))
    fig.subplots_adjust(left=.068, right=.976, top=.984, bottom=.046, hspace=.12)
    river_map(axes[0], summary, coast, True)
    river_map(axes[1], summary.loc[summary.river_class.eq(CLASSES[-1])], coast, False)
    histogram(axes[2], data)
    for letter, ax in zip("abc", axes):
        ax.text(-.018, 1.012, letter, transform=ax.transAxes, va="bottom", weight="bold", fontsize=10)
    output = ROOT/"figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output/"ed4_river_influence.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
