"""Regenerate the capstone report v2 figures from published aggregates."""

import argparse
import json
from math import inf, nextafter
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, StrMethodFormatter

from render_report_workflow import render_workflow


matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "docs" / "report_figure_inputs.json"
DPI = 300
NAVY = "#234467"
TEAL = "#007A75"
SLATE = "#596879"
TEXT = "#162536"
GRID = "#DBE1E7"
INK = "#17334C"
DARK_TEAL = "#087C80"
BLUE = "#4C7DB6"
RUST = "#C45447"

COMMON_STYLE = {
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
}
ORIGINAL_STYLE = {
    "font.size": 10,
    "axes.labelcolor": TEXT,
    "xtick.color": SLATE,
    "ytick.color": TEXT,
    "text.color": TEXT,
}
ADDITIONAL_STYLE = {
    "font.size": 7,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
}


def original_chart(height, left, bottom, top):
    """Use the layout from the original cohort, Test, and turn-five charts."""
    figure, axis = plt.subplots(figsize=(6.5, height))
    figure.subplots_adjust(left=left, right=0.955, bottom=bottom, top=top)
    for side in ("left", "top", "right"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.tick_params(axis="both", length=0, pad=6)
    axis.grid(axis="x", color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    return figure, axis


def save(figure, destination):
    figure.savefig(destination, dpi=DPI)
    plt.close(figure)


def set_ticks(axis, ticks, number_format):
    axis.xaxis.set_major_locator(FixedLocator(ticks))
    axis.xaxis.set_major_formatter(StrMethodFormatter(number_format))


def plot_cohort(inputs, destination):
    counts = inputs["episode_counts"]
    figure, axis = original_chart(2.27, left=0.382, bottom=0.26, top=0.985)
    bars = axis.barh(
        inputs["labels"], counts, height=0.62, color=[NAVY, NAVY, NAVY, TEAL]
    )
    axis.bar_label(bars, labels=[f"{value:,}" for value in counts], padding=5)
    axis.invert_yaxis()
    axis.set_xlim(0, 199_000)
    set_ticks(axis, [0, 50_000, 100_000, 150_000], "{x:,.0f}")
    axis.set_xlabel("Number of episodes", labelpad=7)
    save(figure, destination)


def new_canvas(width, height):
    # Prevent rounding a requested integer canvas dimension down by a pixel.
    size = (nextafter(width / DPI, inf), nextafter(height / DPI, inf))
    return plt.figure(figsize=size)


def report_axis(figure, bounds, title, xlabel, maximum, ticks):
    axis = figure.add_axes(bounds)
    for side in ("left", "top", "right"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#B1C0C9")
    axis.tick_params(axis="y", length=0, pad=3)
    axis.tick_params(axis="x", length=2.8, pad=2.5)
    axis.grid(axis="x", color="#ECEFF0", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_xlim(0, maximum)
    axis.set_xticks(ticks)
    axis.set_xlabel(xlabel, labelpad=3)
    axis.set_title(title, loc="left", fontsize=8, weight="bold", pad=3)
    return axis


def report_bars(axis, labels, values, colors, value_format):
    bars = axis.barh(labels, values, height=0.62, color=colors)
    axis.bar_label(bars, fmt=value_format, padding=2, fontweight="bold")
    axis.invert_yaxis()


def wrap_tactics(labels):
    return [
        label.replace(" & Brainstorming", " &\nBrainstorming") for label in labels
    ]


def plot_agreement(inputs, labels, destination):
    figure = new_canvas(1290, 663)
    axis = report_axis(
        figure,
        (0.374, 0.178, 0.587, 0.71),
        "Agreement varies across steering labels",
        "Label-level binary Krippendorff’s α",
        0.6,
        [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    )
    report_bars(
        axis, wrap_tactics(labels), inputs["binary_alpha"], DARK_TEAL, "%.3f"
    )
    axis.axvline(
        inputs["set_level_alpha"], color=RUST, linestyle="--", linewidth=1
    )
    plt.setp(
        axis.get_yticklabels(), fontstyle="italic", fontweight="bold", fontsize=6
    )
    save(figure, destination)


def plot_annotations(inputs, destination):
    figure = new_canvas(1350, 499)
    left = report_axis(
        figure,
        (0.204, 0.237, 0.293, 0.619),
        "Multi-label turns",
        "Share (%)",
        65,
        [0, 20, 40, 60],
    )
    report_bars(
        left,
        inputs["labels"],
        inputs["multi_label_percent"],
        [BLUE, DARK_TEAL, RUST],
        "%.1f%%",
    )
    right = report_axis(
        figure,
        (0.735, 0.237, 0.23, 0.619),
        "Silver macro F1",
        "Against human reference",
        0.48,
        [0, 0.2, 0.4],
    )
    report_bars(
        right,
        inputs["labels"][:2],
        inputs["silver_macro_f1"],
        [BLUE, DARK_TEAL],
        "%.3f",
    )
    save(figure, destination)


def plot_same_turn_dsat(inputs, destination):
    figure = new_canvas(1483, 416)
    axis = report_axis(
        figure,
        (0.246, 0.284, 0.54, 0.544),
        "Same-turn DSAT gap shrinks after accounting for context",
        "Difference in observed DSAT rate (percentage points)",
        27,
        range(0, 26, 5),
    )
    report_bars(
        axis,
        inputs["labels"],
        inputs["gap_percentage_points"],
        [RUST, BLUE, DARK_TEAL],
        "%.1f pp",
    )
    save(figure, destination)


def plot_dev_comparison(inputs, labels, destination):
    figure = new_canvas(1488, 748)
    axis = figure.add_axes((0.304, 0.11, 0.538, 0.794))
    values = [*inputs["label_f1"], inputs["macro_f1"]]
    colors = LinearSegmentedColormap.from_list(
        "report_scores", ["#F2F6F6", "#9DC9CA", "#087B80", "#17334C"]
    )
    axis.imshow(values, vmin=0, vmax=0.8, cmap=colors, aspect="auto")
    axis.set_xticks(
        range(len(inputs["models"])),
        [name.replace(" ", "\n", 1) for name in inputs["models"]],
        fontsize=5.6,
    )
    axis.set_yticks(
        range(len(values)), [*wrap_tactics(labels), "Macro F1"], fontweight="bold"
    )
    plt.setp(axis.get_yticklabels()[:-1], fontstyle="italic", fontsize=5.6)
    axis.tick_params(axis="both", length=0, pad=3)
    axis.set_title(
        "Classifier F1 on the same human-reviewed Dev turns",
        loc="left",
        fontsize=8,
        weight="bold",
        pad=3,
    )
    for spine in axis.spines.values():
        spine.set_visible(False)
    axis.axhline(len(labels) - 0.5, color="white", linewidth=1.8)
    for row, scores in enumerate(values):
        for column, score in enumerate(scores):
            axis.text(
                column,
                row,
                f"{score:.3f}",
                ha="center",
                va="center",
                color="white" if score >= 0.49 else INK,
                fontweight="bold" if row == len(labels) else "normal",
                fontsize=6,
            )
    save(figure, destination)


def plot_protected_test(inputs, labels, destination):
    ranked = sorted(zip(inputs["f1_by_label"], labels), reverse=True)
    scores, ranked_labels = zip(*ranked)
    labels = [
        label.replace(" & Brainstorming", "\n& Brainstorming")
        for label in ranked_labels
    ]
    figure, axis = original_chart(3.52, left=0.381, bottom=0.173, top=0.891)
    bars = axis.barh(labels, scores, height=0.59, color=NAVY, zorder=3)
    axis.bar_label(bars, fmt="%.3f", padding=5)
    macro_f1 = inputs["macro_f1"]
    axis.axvline(
        macro_f1,
        color=SLATE,
        linewidth=1.2,
        linestyle=(0, (3, 2)),
        label=f"Macro F1  {macro_f1:.3f}",
    )
    axis.legend(
        loc="lower left", bbox_to_anchor=(0, 1.005), borderaxespad=0, frameon=False
    )
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    set_ticks(axis, [0, 0.2, 0.4, 0.6, 0.8, 1], "{x:.1f}")
    axis.set_xlabel("F1 score", labelpad=7)
    save(figure, destination)


def plot_repetition(inputs, destination):
    figure = new_canvas(1611, 489)
    left = report_axis(
        figure,
        (0.25, 0.24, 0.272, 0.614),
        "Correction → correction",
        "Share of subsequent turns (%)",
        80,
        [0, 20, 40, 60, 80],
    )
    report_bars(
        left,
        inputs["next_turn_labels"],
        inputs["correction_next_turn_percent"],
        [DARK_TEAL, "#637585"],
        "%.1f%%",
    )
    right = report_axis(
        figure,
        (0.698, 0.24, 0.271, 0.614),
        "Any repeated tactic",
        "Share of episodes (%)",
        120,
        [0, 25, 50, 75, 100],
    )
    report_bars(
        right,
        inputs["episode_length_labels"],
        inputs["repeated_tactic_percent"],
        [BLUE, DARK_TEAL],
        "%.1f%%",
    )
    save(figure, destination)


def plot_turn_five(inputs, destination):
    labels = inputs["labels"]
    figure, axis = original_chart(2.62, left=0.317, bottom=0.22, top=0.85)
    for description, scores, offset, color in (
        ("Tactic present", inputs["tactic_present_mean"], -0.18, TEAL),
        ("Tactic absent", inputs["tactic_absent_mean"], 0.18, SLATE),
    ):
        positions = [index + offset for index in range(len(labels))]
        bars = axis.barh(positions, scores, height=0.30, label=description, color=color)
        axis.bar_label(bars, fmt="%.3f", padding=5)
    axis.set_yticks(range(len(labels)), labels)
    axis.invert_yaxis()
    axis.set_xlim(0, 0.274)
    set_ticks(axis, [0, 0.05, 0.10, 0.15, 0.20, 0.25], "{x:.2f}")
    axis.set_xlabel("Mean Aggravation score after turn 5", labelpad=7)
    axis.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        borderaxespad=0,
        ncols=2,
        frameon=False,
    )
    save(figure, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "figures" / "report",
        help="PNG output directory",
    )
    output = parser.parse_args().output_dir
    output.mkdir(parents=True, exist_ok=True)
    inputs = json.loads(INPUTS.read_text(encoding="utf-8"))
    labels = inputs["steering_labels"]

    with plt.rc_context({**COMMON_STYLE, **ORIGINAL_STYLE}):
        plot_cohort(inputs["cohort"], output / "figure-02-cohort.png")
        plot_protected_test(
            inputs["protected_test"], labels, output / "figure-07-gold-test.png"
        )
        plot_turn_five(inputs["turn_five"], output / "figure-09-turn-five.png")

    with plt.rc_context({**COMMON_STYLE, **ADDITIONAL_STYLE}):
        plot_agreement(inputs["agreement"], labels, output / "figure-03-agreement.png")
        plot_annotations(
            inputs["annotation_comparison"], output / "figure-04-gold-silver.png"
        )
        plot_same_turn_dsat(
            inputs["same_turn_dsat"], output / "figure-05-same-turn-dsat.png"
        )
        plot_dev_comparison(
            inputs["development_comparison"],
            labels,
            output / "figure-06-dev-models.png",
        )
        plot_repetition(inputs["train_repetition"], output / "figure-08-repetition.png")

    render_workflow(output / "figure-01-workflow.png")
    print(f"Rendered all nine capstone report figures in {output.resolve()}")


if __name__ == "__main__":
    main()
