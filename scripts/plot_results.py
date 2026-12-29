#!/usr/bin/env python3
"""Draw the figures from results/evaluation.json and results/pose_noise.json."""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

MATCHERS = ("geometry", "label", "appearance")
TITLES = {"geometry": "Geometry", "label": "Geometry + label", "appearance": "Geometry + appearance"}
MASKS = {"truth": "True masks", "yoloe": "YOLOE masks"}
LIGHT = dict(surface="#ffffff", ink="#191919", soft="#666666", grid="#e6e6e6",
             geometry="#257de0", label="#f47230", appearance="#00b894")
DARK = dict(surface="#12151c", ink="#efefef", soft="#a8adb8", grid="#2a2f3a",
            geometry="#338ced", label="#e76624", appearance="#00a888")


def style(ax, c):
    ax.set_facecolor(c["surface"])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0, colors=c["soft"])


def bars(evaluation, path, c, scale=1.0):
    """Moved objects found again, and wrong pairs, for every matcher and mask source."""
    moved = sum(o["kind"] == "moved" for o in evaluation["truth"]["objects"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=c["surface"], gridspec_kw={"wspace": 0.08})
    size = 12 * scale
    for ax, key, title, limit in ((axes[0], "moved_correct", f"Moved objects found again (of {moved})", moved),
                                  (axes[1], "wrong_pairs", "Wrong pairs (fewer is better)", None)):
        style(ax, c)
        top = limit or max(r["counts"][key] for r in evaluation["runs"].values())
        y, ticks, names = 0.0, [], []
        for source in MASKS:
            ax.text(0, y - 0.72, MASKS[source], color=c["ink"], fontsize=size, fontweight="bold", va="center")
            for m in MATCHERS:
                v = evaluation["runs"][f"{source}/{m}"]["counts"][key]
                if limit:
                    ax.barh(y, limit, 0.56, color=c["grid"], zorder=1)
                if v:
                    r = 0.012 * top
                    ax.add_patch(FancyBboxPatch((r, y - 0.28), v - 2 * r, 0.56, boxstyle=f"round,pad=0,rounding_size={r}",
                                                mutation_aspect=0.56 / (0.09 * top), fc=c[m], ec="none", zorder=2))
                    ax.barh(y, v / 2, 0.56, color=c[m], zorder=2)
                ax.text(v + 0.02 * top, y, str(v), color=c["ink"], fontsize=size * 1.15, va="center", fontweight="bold", zorder=3)
                ticks.append(y)
                names.append(TITLES[m])
                y += 0.82
            y += 0.85
        ax.set_ylim(y - 1.0, -1.15)
        ax.set_xlim(0, top * 1.08)
        ax.set_xticks([])
        ax.set_yticks(ticks, names if ax is axes[0] else [""] * len(ticks), fontsize=size, color=c["ink"])
        ax.set_title(title, color=c["ink"], fontsize=size * 1.15, loc="left", pad=12)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=c["surface"], pad_inches=0.25)
    plt.close(fig)


def drift_lines(noise, moved, path, c):
    """Mean over the seeds as a line, lowest and highest seed as a band."""
    panels = (("moved_correct", f"Moved objects found again (of {moved})"), ("wrong_pairs", "Wrong pairs"),
              ("unchanged_reported_changed", "Unchanged objects reported as changed"))
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), facecolor=c["surface"], sharex=True, sharey="col",
                             gridspec_kw={"hspace": 0.16, "wspace": 0.2})
    for row, source in zip(axes, MASKS):
        for ax, (key, title) in zip(row, panels):
            style(ax, c)
            ax.grid(axis="y", color=c["grid"], lw=0.8)
            for m in MATCHERS:
                values = {}
                for x in noise:
                    if x["masks"] == source and x["matcher"] == m:
                        values.setdefault(100 * x["drift_rms_m"], []).append(x[key])
                d = sorted(values)
                ax.fill_between(d, [min(values[k]) for k in d], [max(values[k]) for k in d], color=c[m], alpha=0.14, lw=0)
                ax.plot(d, [np.mean(values[k]) for k in d], color=c[m], lw=2, marker="o", ms=5, mec=c["surface"], label=TITLES[m])
            if ax in axes[0]:
                ax.set_title(title, loc="left", fontsize=12, color=c["ink"], pad=10)
            if ax is row[0]:
                ax.set_ylabel(MASKS[source], fontsize=12, fontweight="bold", color=c["ink"], labelpad=10)
            ax.set_xticks([0, 1, 2, 5, 10])
            ax.set_ylim(0, moved if key == "moved_correct" else None)
    for ax in axes[1]:
        ax.set_xlabel("Added pose drift, RMS (cm)", color=c["soft"])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.115, 0.985), ncol=3,
               frameon=False, labelcolor=c["ink"], fontsize=11)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=c["surface"], pad_inches=0.25)
    plt.close(fig)


def draw(folder):
    evaluation = json.loads((folder / "evaluation.json").read_text())
    bars(evaluation, folder / "matchers.png", LIGHT)
    if (folder / "pose_noise.json").exists():
        moved = sum(k == "moved" for k in evaluation["truth"]["measured"].values())
        drift_lines(json.loads((folder / "pose_noise.json").read_text()), moved, folder / "pose_noise.png", LIGHT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, nargs="?", default=Path(__file__).resolve().parents[1] / "results")
    draw(p.parse_args().results)
