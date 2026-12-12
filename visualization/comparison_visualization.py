"""Plot the published aggregate metrics without loading recordings."""

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pipeline.storage import atomic

METRICS = (
    ("standardized_mae", "MAE"), ("standardized_mse", "MSE"), ("standardized_rmse", "RMSE"),
    ("pearson_r", "Pearson r"), ("f1", "Beat F1"), ("ibi_mae_ms", "IBI MAE (ms)"),
    ("coverage", "Matched coverage"),
)
LABELS = {"A1": "A1", "A2": "A2", "B1": "B1", "B2": "B2",
          "face_modified_pos": "Direct POS", "face_chrom": "Direct CHROM"}
COLORS = dict(zip(LABELS, ("#326397", "#42a2b0", "#855e93", "#d77a37", "#5e6777", "#9a8665"), strict=True))


def save(fig, path):
    atomic(path, lambda stream: fig.savefig(stream, format="png", dpi=155, facecolor="white"))
    plt.close(fig)
    return path


def render_aggregate(source, output):
    with source.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    output.mkdir(parents=True, exist_ok=True)
    for mode, name, heading in (("nominal", "nominal", "Nominal alignment"),
                                ("exploratory_lag_polarity", "fitted", "Exploratory lag and polarity fit")):
        for support, suffix, subtitle in (("grouped_common", "grouped", "Four grouped methods"),
                                          ("with_baselines_common", "baselines", "Grouped and direct-face methods")):
            entries = [row for row in rows if (row["support"], row["alignment"]) == (support, mode)]
            labels = [LABELS[row["method"]] for row in entries]
            colors = [COLORS[row["method"]] for row in entries]
            fig, axes = plt.subplots(2, 4, figsize=(13, 6.5), layout="constrained")
            fig.suptitle(f"{heading} | {subtitle}", fontsize=16)
            for axis, (key, title) in zip(axes.flat, METRICS):
                values = [float(row[key]) for row in entries]
                axis.bar(range(len(entries)), values, color=colors, zorder=3)
                axis.axhline(0, color="#5e6777", linewidth=.8)
                axis.set_xticks(range(len(entries)), labels, rotation=35 if len(entries) > 4 else 0, fontsize=8)
                axis.set_title(title, loc="left")
                axis.grid(axis="y", alpha=.2)
                axis.spines[["top", "right"]].set_visible(False)
                if key in {"f1", "coverage"}:
                    axis.set_ylim(0, 1)
                elif key == "pearson_r":
                    axis.set_ylim(-1, 1)
            axes.flat[-1].axis("off")
            axes.flat[-1].text(.05, .65, "10 recordings\nEqual recording weights\nAvailable values per metric",
                               transform=axes.flat[-1].transAxes, va="top", color="#404b61")
            fig.savefig(output / f"aggregate_{name}_{suffix}.png", dpi=135)
            plt.close(fig)
