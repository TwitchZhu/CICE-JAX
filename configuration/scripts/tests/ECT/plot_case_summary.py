"""Summarize eight equally weighted date/hemisphere cases and plot forecast errors."""

import argparse
import csv
from itertools import product
from pathlib import Path

from plot_ensemble import (LEADS, FIELDS, REGIONS, COLORS, DISPLAY_UNITS, FIELD_SYMBOLS,
                           PAIR_LABELS, configure_font, records, save)
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator
import numpy as np


def collect(folder):
    dates = ("20050101", "20050401", "20050701", "20051001")
    cases = list(product(dates, REGIONS))
    cells = {}
    for row in records(folder, "seasonal.csv"):
        if row["region"] not in REGIONS:
            continue
        key = row["field"], int(row["step"]), row["metric"], row["start"], row["region"]
        if key in cells:
            raise ValueError(f"Duplicate case: {key}")
        cells[key] = float(row["D_F"]), float(row["D_J"])
    groups = {}
    for field, step, metric in product(FIELDS, (0, *LEADS), ("RMSE", "MAE")):
        key = field, step, metric
        values = np.array([cells[(*key, *case)] for case in cases])
        if not np.all(np.isfinite(values) & (values >= 0)):
            raise ValueError(f"Invalid case errors: {key}")
        groups[key] = values
    return groups


def write_summary(folder, groups):
    with (folder / "eight_case_mean.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("field", "step", "metric", "unit", "cases", "mean_F", "mean_J", "ratio", "increase_pct"))
        for (field, step, metric), values in groups.items():
            f, j = values.mean(axis=0)
            writer.writerow((field, step, metric, FIELDS[field][1], len(values), f, j,
                             j/f if f else None, 100*(j-f)/f if f else None))


def rmse_curves(folder, groups):
    fig, panels = plt.subplots(3, 2, figsize=(11, 9), layout="constrained")
    fig.suptitle("RMSE by forecast lead time", fontsize=17)
    for ax, (field, (name, _)) in zip(panels.flat, FIELDS.items()):
        factor, unit = DISPLAY_UNITS[field]
        values = np.stack([groups[field, lead, "RMSE"] for lead in LEADS]) * factor
        for k, color in enumerate(COLORS):
            q1, median, q3 = np.percentile(values[:, :, k], [25, 50, 75], axis=1)
            ax.plot(list(LEADS), median, color=color, linestyle=("--", "-")[k],
                    marker=("s", "o")[k], markersize=4, label=PAIR_LABELS[k])
            ax.fill_between(list(LEADS), q1, q3, color=color, alpha=.18)
        ax.set_xscale("log")
        ax.set_xticks(list(LEADS), LEADS.values(), fontsize=8, rotation=35, ha="right")
        ax.set_ylim(bottom=0)
        ax.set_ylabel(f"RMSE ({unit})")
        ax.set_title(f"{name} ({FIELD_SYMBOLS[field]})", fontsize=12)
        ax.grid(axis="y", color=".9")
    legend_ax = panels.flat[-1]
    legend_ax.axis("off")
    legend_ax.legend(*panels.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    save(fig, folder, "eight_case_rmse_curves")


def case_boxes(folder, groups, metric):
    fig, axes = plt.subplots(5, 2, figsize=(11, 12), width_ratios=(1.55, 6), sharex="col")
    fig.subplots_adjust(left=.22, right=.98, top=.90, bottom=.08, hspace=.16, wspace=.22)
    fig.suptitle(f"{metric} distributions by forecast lead time", fontsize=17, y=.988)
    handles = [Patch(facecolor=c, edgecolor=c, alpha=.55, label=label) for c, label in zip(COLORS, PAIR_LABELS)]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.55, .966), ncol=2, frameon=False)
    axes[0, 0].set_title("First hour")
    axes[0, 1].set_title("6 hours to 90 days")
    leads = list(LEADS)
    for row, (field, (name, _)) in enumerate(FIELDS.items()):
        factor, unit = DISPLAY_UNITS[field]
        for ax, times in zip(axes[row], (leads[:1], leads[1:])):
            values = np.stack([groups[field, lead, metric] for lead in times]) * factor
            if np.min(values) <= 0:
                raise ValueError(f"Log-scale {metric} requires positive forecast values: {field}, {times}")
            x = np.arange(len(times))
            for k, color in enumerate(COLORS):
                positions = x + (-.19, .19)[k]
                cases = values[:, :, k]
                ax.boxplot(cases.T, positions=positions, widths=.32, manage_ticks=False,
                           patch_artist=True, whis=(0, 100), showmeans=False, showfliers=False,
                           boxprops=dict(edgecolor=color, facecolor=color, alpha=.45),
                           whiskerprops=dict(color=color), capprops=dict(color=color),
                           medianprops=dict(color="#222222", linewidth=1.3))
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=5))
            ax.set_xlim(-.5, len(times)-.5)
            ax.set_xticks(x, [LEADS[t] for t in times])
            ax.grid(axis="y", color=".86", linewidth=.7)
            ax.set_axisbelow(True)
        axes[row, 0].set_ylabel(f"{name}\n{FIELD_SYMBOLS[field]} {metric} ({unit})", fontsize=10)
    save(fig, folder, f"eight_case_{metric.lower()}_boxes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--font", type=Path)
    args = parser.parse_args()
    configure_font(args.font)
    data = collect(args.results)
    write_summary(args.results, data)
    rmse_curves(args.results, data)
    for metric in ("RMSE", "MAE"):
        case_boxes(args.results, data, metric)
