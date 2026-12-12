"""Render extraction, filtering, ranking, and selected waveform evidence."""
import matplotlib.pyplot as plt
import numpy as np

from evaluation.alignment import FITTED, NOMINAL
from visualization.comparison_visualization import COLORS, LABELS, save

BEFORE = "#6b7280"
AFTER = "#18796b"


def candidates_figure(path, title, time, traces, filtered=None):
    fig, axes = plt.subplots(4, 2, sharex=True, figsize=(12, 8), layout="constrained")
    fig.suptitle(title)
    for group, ax in enumerate(axes.flat):
        ax.plot(time, traces[:, group], color=BEFORE if filtered is not None else AFTER,
                label="Before final filter", lw=.7)
        if filtered is not None:
            ax.plot(time, filtered[:, group], color=AFTER, label="After final filter", lw=.85)
        if not np.isfinite(traces[:, group]).any():
            ax.text(.02, .8, "No finite samples", transform=ax.transAxes, fontsize=8)
        ax.set_title(f"Group {group}", fontsize=9)
        ax.grid(alpha=.18)
    if filtered is not None:
        axes.flat[0].legend(ncols=2, fontsize=8)
    fig.supxlabel("Decoder seconds")
    fig.supylabel("Candidate amplitude")
    return save(fig, path)


def selection_figure(path, title, scores, eligible, selected):
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    ax.bar(range(8), scores, color=[AFTER if i == selected else "#6d99bd" if eligible[i] else "#bfc2c9"
                                   for i in range(8)])
    ax.set_xticks(range(8))
    ax.set_xlabel("Colour group")
    ax.set_ylabel("Spectral concentration × coverage")
    ax.set_title(title + (f"  |  selected group {selected}" if selected >= 0 else "  |  no eligible group"))
    ax.grid(axis="y", alpha=.22)
    return save(fig, path)


def waveform_figure(path, title, time, wave):
    fig, ax = plt.subplots(figsize=(11, 3.4), layout="constrained")
    ax.plot(time, wave, color=AFTER, lw=.85)
    ax.set(title=title, xlabel="Decoder seconds", ylabel="Standardized amplitude")
    ax.grid(alpha=.18)
    return save(fig, path)


def comparisons(path, title, time, pairs, zoom=None):
    fig, axes = plt.subplots(len(pairs), 1, sharex=True, figsize=(11.5, 1.85*len(pairs)+1.1),
                             layout="constrained", squeeze=False)
    fig.suptitle(title)
    for ax, (method, condition, values) in zip(axes[:, 0], pairs, strict=True):
        color = COLORS.get(method, AFTER)
        ax.plot(time, values[:, 1], color="#515762", lw=.85, alpha=.78, label="Contact PPG")
        ax.plot(time, values[:, 0], color=color, lw=.9, label="Video reconstruction")
        label = "Primary nominal" if condition == NOMINAL else "Exploratory lag and polarity fit"
        ax.set_title(f"{LABELS.get(method, method)}  |  {label}", loc="left", fontsize=8.5)
        ax.grid(alpha=.18)
        if zoom is not None:
            ax.set_xlim(*zoom)
    axes[0, 0].legend(ncols=2, fontsize=8)
    fig.supxlabel("Decoder seconds")
    fig.supylabel("Standardized amplitude")
    return save(fig, path)


def evaluation_figures(folder, recording, method, time, nominal, fitted, zoom):
    pairs = [(method, NOMINAL, nominal), (method, FITTED, fitted)]
    comparisons(folder/"nominal.png", recording, time, pairs[:1])
    comparisons(folder/"exploratory_aligned.png", recording, time, pairs[1:])
    comparisons(folder/"five_second_zoom.png", recording, time, pairs, zoom)
