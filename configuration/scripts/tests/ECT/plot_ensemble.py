"""Plot the gx1 ECT RMSE ratios and the distribution of seasonal MAE values."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np


LEADS = {1: "1 h", 6: "6 h", 24: "1 d", 120: "5 d", 720: "30 d", 1440: "60 d", 2160: "90 d"}
FIELDS = {"aice": ("Ice concentration", "1"), "hi": ("Equivalent ice thickness", "m"), "hs": ("Equivalent snow thickness", "m"),
          "uvel": ("Ice velocity, x", "m/s"), "vvel": ("Ice velocity, y", "m/s")}
REGIONS = {"north": "Northern Hemisphere", "south": "Southern Hemisphere"}
DISPLAY_UNITS = {"aice": (100, "pp"), "hi": (1000, "mm"), "hs": (1000, "mm"),
                 "uvel": (1000, "mm/s"), "vvel": (1000, "mm/s")}
FIELD_SYMBOLS = {"aice": "aice", "hi": "vice", "hs": "vsno", "uvel": "uvel", "vvel": "vvel"}
COLORS = ("#1769a8", "#c43936")
PAIR_LABELS = ("CICE internal differences", "CICE-JAX v.s. CICE")


def records(folder, filename):
    with (folder / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def rmse_figure(folder):
    values = {(r["region"], r["field"], int(r["step"])): float(r["ratio"])
              for r in records(folder, "four_season.csv") if r["metric"] == "RMSE" and int(r["step"])}
    panels = [np.array([[values[region, field, lead] for lead in LEADS] for field in FIELDS])
              for region in REGIONS]
    extent = max(0.05, max(np.abs(panel - 1).max() for panel in panels))
    norm = TwoSlopeNorm(vcenter=1, vmin=1-extent, vmax=1+extent)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.0), sharey=True)
    fig.subplots_adjust(left=.20, right=.99, top=.74, bottom=.18, wspace=.09)
    fig.suptitle("RMSE relative to CICE internal differences", fontsize=17, y=.98)
    for ax, title, panel in zip(axes, REGIONS.values(), panels):
        im = ax.imshow(panel, cmap="RdBu_r", norm=norm, aspect="auto")
        ax.set_title(title, fontsize=13)
        ax.set_xticks(range(len(LEADS)), LEADS.values(), fontsize=9)
        ax.set_yticks(range(len(FIELDS)), [f"{name}  {FIELD_SYMBOLS[f]}" for f, (name, _) in FIELDS.items()], fontsize=10)
        ax.tick_params(length=0, pad=5)
        for (i, j), value in np.ndenumerate(panel):
            r, g, b, _ = im.cmap(norm(value))
            ink = "#ffffff" if .2126*r + .7152*g + .0722*b < .52 else "#142027"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=ink, fontsize=11)
        for spine in ax.spines.values():
            spine.set_visible(False)
    save(fig, folder, "rmse_ratio")


def mae_figure(folder):
    rows = records(folder, "seasonal.csv")
    lookup = {(r["field"], r["region"], int(r["step"]), r["start"]): r for r in rows if r["metric"] == "MAE"}
    dates = sorted({k[-1] for k in lookup})
    x = np.arange(len(LEADS))
    fig, axes = plt.subplots(5, 2, sharex=True, sharey="row", figsize=(12, 12.4))
    fig.subplots_adjust(left=.105, right=.985, top=.89, bottom=.079, hspace=.14, wspace=.075)
    fig.suptitle("Mean absolute error across four start dates", fontsize=18, y=.986)
    keys = [Patch(facecolor=c, alpha=.48, edgecolor=c, label=label) for c, label in
            zip(COLORS, PAIR_LABELS)]
    fig.legend(handles=keys, loc="upper center", bbox_to_anchor=(.52, .956), ncol=2, frameon=False)
    for i, (field, (name, unit)) in enumerate(FIELDS.items()):
        for j, (region, title) in enumerate(REGIONS.items()):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(title, fontsize=13)
            if j == 0:
                ax.set_ylabel(f"{name}\n{FIELD_SYMBOLS[field]} ({unit})", fontsize=9)
            all_values = []
            for key, c, dx in zip(("D_F", "D_J"), COLORS, (-.19, .19)):
                groups = [[float(lookup[field, region, lead, date][key]) for date in dates] for lead in LEADS]
                all_values.extend(np.ravel(groups))
                pos = x + dx
                ax.boxplot(groups, positions=pos, widths=.31, patch_artist=True, whis=(0, 100), manage_ticks=False,
                           showmeans=False, showfliers=False,
                           boxprops=dict(facecolor=c, edgecolor=c, alpha=.38), whiskerprops=dict(color=c),
                           capprops=dict(color=c), medianprops=dict(color="black", linewidth=1.1))
            if min(all_values) <= 0:
                raise ValueError(f"The log-scale MAE plot requires positive forecast values: {field}/{region}")
            ax.set_yscale("log")
            ax.grid(axis="y", color=".87", linewidth=.6)
            ax.set_axisbelow(True)
            ax.set_xlim(-.55, len(LEADS)-.45)
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(labelsize=9)
    for ax in axes[-1]:
        ax.set_xticks(x, LEADS.values())
    fig.text(.52, .015, "Boxes span the interquartile range across four start dates. Lines mark medians and whiskers extend to the minimum and maximum.\n"
             "Logarithmic y-axis; both hemispheres share the same scale for each variable.", ha="center", fontsize=10)
    save(fig, folder, "seasonal_mae")


def configure_font(font):
    if font:
        font_manager.fontManager.addfont(font)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    else:
        plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the comparison CSVs")
    parser.add_argument("--font", type=Path, help="Optional font file")
    args = parser.parse_args()
    configure_font(args.font)
    rmse_figure(args.results)
    mae_figure(args.results)
