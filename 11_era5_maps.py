from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
from netCDF4 import Dataset


ROOT = Path(__file__).resolve().parent
FIELDS = (
    ("wave_height_m", "Significant wave height (m)", [1, 2, 3]),
    ("swell_height_m", "Significant height of swell (m)", [1, 1.5, 2, 2.5, 3]),
    ("wind_wave_height_m", "Significant height of wind waves (m)", [.5, 1, 1.5, 2]),
    ("wave_period_s", "Mean wave period (s)", [5, 6, 7, 8, 9, 10]),
    ("sst_k", "Sea-surface temperature (K)", [280, 290, 300]),
    ("precipitation_m", "Total precipitation (m)", [.002, .004, .006]),
)


def plot(grids, coast):
    lon, lat = grids["longitude"][:], grids["latitude"][:]
    points = np.column_stack([coast["longitude"][:], coast["latitude"][:]])
    breaks = np.flatnonzero(~np.isfinite(points[:, 0]))
    rings = [ring[np.isfinite(ring[:, 0])] for ring in np.split(points, breaks + 1) if len(ring) > 3]
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 9,
                         "axes.linewidth": .6, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    fig, axes = plt.subplots(3, 2, figsize=(8.7, 6.95))
    fig.subplots_adjust(left=.041, right=.944, bottom=.036, top=.966, wspace=.19, hspace=.31)
    for i, (ax, (field, title, ticks)) in enumerate(zip(axes.flat, FIELDS)):
        stride = 2 if i < 4 else 1
        z = grids[field][::stride, ::stride]
        step = (lon[1] - lon[0]) * stride
        west, east = lon[0] - step/2, lon[::stride][-1] + step/2
        south, north = lat[::stride][-1] - step/2, lat[0] + step/2
        color_range = np.nanpercentile(z, [5, 95])
        im = ax.imshow(z, extent=(west, east, south, north), origin="upper", aspect="auto",
                       interpolation="nearest", cmap="RdBu_r", vmin=color_range[0], vmax=color_range[1])
        ax.add_collection(PolyCollection(rings, facecolors="#f4f4f4", edgecolors="#222",
                                         linewidths=.13, rasterized=True))
        ax.set(xlim=(-180, 180), ylim=(-60, 85), xticks=np.arange(-150, 151, 50) if i < 4 else [-100, 0, 100],
               yticks=np.arange(-50, 76, 25))
        ax.tick_params(length=2.7, width=.55, pad=1.5)
        ax.set_title(title, fontsize=11, pad=4)
        ax.text(0, 1.035, "abcdef"[i], transform=ax.transAxes, va="bottom", weight="bold", fontsize=11)
        cb = fig.colorbar(im, cax=ax.inset_axes([1.009, 0, .026, 1]), ticks=ticks)
        cb.ax.tick_params(length=0, pad=2, labelsize=8.5)
        cb.outline.set_linewidth(.5)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "ed3_era5_maps.pdf", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    with Dataset(ROOT / "data/environment.nc") as ds:
        ds.set_auto_mask(False)
        plot(ds["era5"], ds["coastline"])
