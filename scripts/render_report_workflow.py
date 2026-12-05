"""Render the Stage I–III workflow in Figure 1 of the v2 capstone report."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.path import Path as PlotPath


# Coordinates follow the original high-contrast Mermaid diagram.
SOURCE_WIDTH = 3753
SOURCE_HEIGHT = 4485
DPI = 300
OUTPUT_WIDTH = 1713
OUTPUT_HEIGHT = 2048
POINTS_PER_SOURCE_PIXEL = 72 * OUTPUT_WIDTH / (DPI * SOURCE_WIDTH)

FONT = "DejaVu Sans"
TEXT = "#142539"
HEADER = "#172A35"
EDGE = "#24384D"
STAGE_BACKGROUND = "#F7F9FC"
STAGE_BORDER = "#66778D"
DATA = ("#123C5B", "#0C2B42")
MODEL = ("#443066", "#302146")
HELD_OUT = ("#72400D", "#4B2908")
ANALYSIS = ("#194C43", "#10352F")


def _text(ax, x, y, label, size, *, color=TEXT, bold=True, center=True):
    ax.text(
        x,
        y,
        label,
        color=color,
        fontfamily=FONT,
        fontsize=size * POINTS_PER_SOURCE_PIXEL,
        fontweight="bold" if bold else "normal",
        ha="center" if center else "left",
        va="center",
        zorder=4,
    )


def _rectangle(ax, bounds, facecolor, edgecolor, linewidth, *, zorder):
    left, top, right, bottom = bounds
    ax.add_patch(
        Rectangle(
            (left, top),
            right - left,
            bottom - top,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            zorder=zorder,
        )
    )


def _stage(ax, bounds, heading):
    left, top, right, _ = bounds
    _rectangle(ax, bounds, STAGE_BACKGROUND, STAGE_BORDER, 0.55, zorder=0)
    _text(ax, (left + right) / 2, top + 60, heading, 55)


def _node(ax, bounds, palette, label):
    left, top, right, bottom = bounds
    facecolor, edgecolor = palette
    _rectangle(ax, bounds, facecolor, edgecolor, 0.55, zorder=2)
    lines = label.split("\n")
    line_height = 65
    first_line_y = (top + bottom - (len(lines) - 1) * line_height) / 2
    for index, line in enumerate(lines):
        y = first_line_y + index * line_height
        _text(ax, (left + right) / 2, y, line, 47, color="#FFFFFF")


def _arrow(ax, points, *, dashed=False, tip=True):
    codes = [PlotPath.MOVETO] + [PlotPath.CURVE4] * (len(points) - 1)
    if len(points) == 2:
        codes[1] = PlotPath.LINETO
    ax.add_patch(
        FancyArrowPatch(
            path=PlotPath(points, codes),
            arrowstyle="-|>" if tip else "-",
            color=EDGE,
            linewidth=0.73,
            linestyle=(0, (3, 2)) if dashed else "solid",
            mutation_scale=4.8,
            zorder=3,
        )
    )


def _draw_data_stage(ax):
    _stage(ax, (120, 432, 3634, 1244), "Stage I · Data and annotation")
    _node(
        ax, (191, 650, 752, 973), DATA,
        "Prepare and\naudit\nWildFeedback\n1.1.1–1.1.4",
    )
    _node(
        ax, (892, 618, 1455, 1005), DATA,
        "Link WildChat\nand build the\nintegrated PKW\n"
        "turn dataset\n1.2.1–1.2.4",
    )
    _node(
        ax, (1595, 729, 2158, 1182), DATA,
        "Define the\nsteering\ntaxonomy and\nprepare Gold\nand Silver labels\n"
        "1.3.1–1.3.8",
    )
    _node(
        ax, (2298, 618, 2861, 1005), DATA,
        "Prepare classifier\ninputs and\nfreeze modeling\nsplits\n1.4.1–1.4.2",
    )
    _node(
        ax, (3000, 650, 3563, 973), DATA,
        "Explore the\ndevelopment\ndata\n1.4.3",
    )
    _arrow(ax, [(752, 811), (892, 811)])
    _arrow(
        ax,
        [(1455, 924), (1506, 948), (1550, 956), (1595, 956)],
        dashed=True,
    )
    _arrow(
        ax,
        [
            (1455, 696),
            (1506, 669),
            (1634, 669),
            (1875, 668),
            (2102, 668),
            (2252, 668),
            (2298, 696),
        ],
    )
    _arrow(ax, [(2158, 956), (2220, 956), (2259, 943), (2298, 924)])
    _arrow(ax, [(2861, 811), (3000, 811)])


def _draw_model_stage(ax):
    _stage(ax, (822, 1453, 2932, 2920), "Stage II · Steering models")
    _node(
        ax, (892, 1777, 1455, 2167), MODEL,
        "Train and tune\nclassical and\nModernBERT\nclassifiers\n"
        "2.1.1 · 2.2.1–2.2.3",
    )
    _node(
        ax, (1595, 1810, 2158, 2135), MODEL,
        "Compare, select,\nand calibrate the\n"
        "steering classifier\n2.3.1–2.3.3",
    )
    _node(
        ax, (2298, 1613, 2861, 1936), HELD_OUT,
        "Evaluate on\nprotected Gold\nTest\n2.3.4",
    )
    _node(
        ax, (2298, 2008, 2861, 2332), MODEL,
        "Package frozen\nsteering\ninference\n2.4.1",
    )
    _node(
        ax, (2298, 2403, 2861, 2857), MODEL,
        "Train a separate\nSAT and DSAT\ndetector on\nfeedback and\n"
        "context\n2.5.1",
    )
    _arrow(ax, [(1455, 1972), (1595, 1972)])
    _arrow(ax, [(2158, 1812), (2213, 1780), (2241, 1774), (2298, 1774)])
    _arrow(ax, [(2158, 2132), (2213, 2164), (2241, 2171), (2298, 2171)])


def _draw_analysis_stage(ax):
    _stage(ax, (822, 3128, 2932, 4380), "Stage III · Sequence analysis")
    _node(
        ax, (892, 3616, 1455, 4006), ANALYSIS,
        "Join PKW turns\nwith steering\npredictions to\n"
        "build sequences\n3.1.1",
    )
    _node(
        ax, (1595, 3272, 2158, 3790), ANALYSIS,
        "Measure\nfeedback and\nbuild\nbenchmarks\nusing detector\n"
        "scores\n3.1.2–3.1.4",
    )
    _node(
        ax, (1595, 3863, 2158, 4318), ANALYSIS,
        "Analyze\ntransitions and\npackage\nsequence\nfeatures\n3.2.1–3.2.2",
    )
    _node(
        ax, (2298, 3681, 2861, 3940), ANALYSIS,
        "Classifier plug-in\nfor App/Chatbot\n3.3.1",
    )
    _arrow(ax, [(1415, 3616), (1502, 3543), (1536, 3532), (1595, 3532)])
    _arrow(ax, [(1415, 4006), (1501, 4079), (1542, 4091), (1595, 4091)])
    _arrow(ax, [(2158, 3532), (2243, 3530), (2338, 3626), (2417, 3681)])
    _arrow(ax, [(2158, 4091), (2243, 4093), (2338, 3997), (2417, 3940)])


def _handoff(ax, start, end, lines):
    center = SOURCE_WIDTH / 2
    _arrow(ax, [(center, start), (center, start + 40)], tip=False)
    _arrow(ax, [(center, end - 40), (center, end)])
    for index, line in enumerate(lines):
        _text(ax, center, (start + end) / 2 + (index - 0.5) * 65, line, 48)


def render_workflow(destination: Path) -> None:
    """Write a self-contained PNG of the original v2 workflow design."""
    figure = Figure(
        figsize=(OUTPUT_WIDTH / DPI, OUTPUT_HEIGHT / DPI),
        dpi=DPI,
        facecolor="white",
    )
    FigureCanvasAgg(figure)
    ax = figure.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, SOURCE_WIDTH), ylim=(SOURCE_HEIGHT, 0))
    ax.set_axis_off()
    _text(
        ax, 100, 142,
        "The Conversationalists notebook workflow · Stages I–III",
        75, color=HEADER, center=False,
    )
    _text(
        ax, 100, 250,
        "Solid arrows show documented output dependencies. Dashed arrows show "
        "conceptual handoffs.",
        43, color=HEADER, bold=False, center=False,
    )
    _text(
        ax, 100, 332,
        "PKW = professional knowledge work. SAT and DSAT = expressed "
        "satisfaction and dissatisfaction.",
        43, color=HEADER, bold=False, center=False,
    )
    _draw_data_stage(ax)
    _draw_model_stage(ax)
    _draw_analysis_stage(ax)
    _handoff(
        ax,
        1244,
        1453,
        ("Modeling splits, PKW turns,", "and feedback annotations"),
    )
    _handoff(
        ax,
        2920,
        3128,
        ("Frozen steering predictions", "and SAT/DSAT scores"),
    )
    figure.savefig(destination, dpi=DPI)
