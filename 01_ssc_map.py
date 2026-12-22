from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cmocean.cm import turbid
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
from matplotlib import ticker

import numpy as np
import pandas as pd
from netCDF4 import Dataset


ROOT = Path(__file__).resolve().parent
SETTINGS = {"Muddy": "D", "Sandy": "^", "Rocky": "o"}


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


def coastal_summary(data, centres):
    data = data.loc[data.geomorphic_setting.isin(SETTINGS)].dropna(subset=["ssc_mg_l", "coastal_slope"])
    groups = cell_groups(data, 5)
    result = groups.agg(ssc=("ssc_mg_l", "mean"), slope=("coastal_slope", "median"),
                        setting=("geomorphic_setting", lambda s: s.value_counts().idxmax()),
                        n=("ssc_mg_l", "size"))
    return result.reindex(pd.MultiIndex.from_arrays(centres.T, names=["x", "y"])).dropna().reset_index()


def composition_inset(ax, gt):
    settings = ["Rocky", "Sandy", "Muddy"]
    counts = gt.value_counts().reindex(settings)
    shares = 100 * counts / counts.sum()
    inset = ax.inset_axes([.055, .07, .21, .245])
    inset.set_xticks(range(3), settings)
    bars = inset.bar(range(3), shares.to_numpy(), color=turbid([.15, .45, .75]), edgecolor="black", linewidth=.55)
    inset.bar_label(bars, labels=[f"{v:.1f}%" for v in shares], fontsize=9, padding=1.2)
    labels = inset.bar_label(bars, labels=[f"{v:,}" for v in counts], label_type="center", fontsize=6.1)
    labels[-1].set_color("white")
    inset.set(ylabel="Segments (%)", ylim=(0, 52), yticks=[0, 20, 40])
    inset.tick_params(length=0, pad=1, labelsize=9)
    inset.spines[["top", "right"]].set_visible(False)
    inset.yaxis.labelpad = 0


def ssc_map(summary, gt, coast, output):
    fig, ax = plt.subplots(figsize=(8.1, 4.4))
    fig.subplots_adjust(left=.056, right=.99, top=.93, bottom=.072)
    draw_coast(ax, coast, .18)
    ax.text(-.025, 1.03, "c", va="bottom", weight="bold", transform=ax.transAxes)
    norm = LogNorm(*np.percentile(summary.ssc, [5, 95]))
    slope_range = np.log10(np.percentile(summary.slope[summary.slope > 0], [5, 95]))

    def area(slope):
        return np.interp(np.log10(slope), slope_range, [50, 180]) * .39

    for setting, marker in SETTINGS.items():
        group = summary.loc[summary.setting == setting]
        scale = .65 if setting == "Muddy" else 1
        dots = ax.scatter(group.x, group.y, c=group.ssc, s=scale*area(group.slope), cmap=turbid,
                          norm=norm, marker=marker, edgecolors="black", linewidths=.45, alpha=.92)
    ax.text(.094, .556, "SSC (mg L⁻¹)", fontsize=9.2, ha="center", transform=ax.transAxes)
    cb = fig.colorbar(dots, cax=ax.inset_axes([.05, .4, .025, .14]), ticks=[10, 100])
    cb.ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
    cb.ax.tick_params(length=2.3, width=.4, pad=2, labelsize=9)
    cb.outline.set_linewidth(.4)
    composition_inset(ax, gt)
    def symbol(marker, size):
        return Line2D([], [], ls="", marker=marker, ms=size, markerfacecolor="white",
                      markeredgecolor="black", markeredgewidth=.55)

    options = dict(loc="lower left", frameon=True, fancybox=True, facecolor="white", edgecolor="black",
                   framealpha=1, fontsize=9, handlelength=1.0, handletextpad=.45,
                   labelspacing=.06, borderpad=.24, borderaxespad=0)
    settings = ax.legend([symbol(m, 5.3) for m in SETTINGS.values()], [s+" coast" for s in SETTINGS],
                         bbox_to_anchor=(.38, .055), **options)
    settings.get_frame().set_linewidth(.4)
    ax.add_artist(settings)
    slopes = np.percentile(summary.slope, [10, 50, 90])
    symbols = [tuple(symbol(m, np.sqrt(area(s)) * (.81 if m == "D" else 1)) for m in SETTINGS.values())
               for s in slopes]
    options.update(handlelength=2.8)
    scale = ax.legend(symbols, [f"{s:.3f}" for s in slopes], bbox_to_anchor=(.66, .055),
                      handler_map={tuple: HandlerTuple(ndivide=None, pad=.27)}, **options)
    scale.get_frame().set_linewidth(.4)
    ax.text(.664, .2, "Coastal slope", transform=ax.transAxes, va="bottom", fontsize=9.15)
    fig.savefig(output / "fig1c_ssc_map.pdf")
    plt.close(fig)


def main():
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 8.5, "axes.linewidth": .55,
                         "pdf.fonttype": 42})
    data = pd.read_csv(ROOT / "data/long_term_ssc.csv", float_precision="round_trip",
                       usecols=["longitude", "latitude", "ssc_mg_l", "coastal_slope", "geomorphic_setting"])
    with Dataset(ROOT / "data/environment.nc") as ds:
        ds.set_auto_mask(False)
        coast = np.column_stack([ds["coastline/longitude"][:], ds["coastline/latitude"][:]])
        centres = np.column_stack([ds["coastal_grid/longitude"][:], ds["coastal_grid/latitude"][:]])
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    ssc_map(coastal_summary(data, centres), data.geomorphic_setting, coast, output)


if __name__ == "__main__":
    main()
