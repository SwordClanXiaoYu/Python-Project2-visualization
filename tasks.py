"""Plot Iris decision regions, class probabilities, and the binary decision plane."""

import matplotlib as mpl
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter

SPECIES = ("setosa", "versicolor", "virginica")
SPECIES_COLORS = ("#3175B7", "#BC621B", "#087F70")
REGION_COLORS = ("#DCE9F7", "#F7E3D1", "#CCE7DF")
MARKERS = ("o", "s", "^")
VERSICOLOR, VIRGINICA = 1, 2
INK, GRAY = "#22313A", "#64727A"

PROBE_A = (5.0, 1.2)
CAMERA_VIEW = (21, -126)
PROBE_GRID = (11, 15, 11)
PROB_CMAP = "viridis"
PROB_LEVELS = np.arange(11) / 10
FEATURE_SYMBOLS = ("$x_2$", "$x_3$", "$x_4$")
LABELS = ("Sepal width, $x_2$ (cm)", "Petal length, $x_3$ (cm)", "Petal width, $x_4$ (cm)")

# At report width (78/88 or 159/180 mm), these sizes print at about 7.5–10 pt.
NOTE_PT, TICK_PT, LABEL_PT, HEADING_PT = 8.5, 9.25, 10.5, 11.5

# main.py creates its axes after importing this module.
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": LABEL_PT,
    "axes.labelsize": LABEL_PT,
    "axes.titlesize": HEADING_PT,
    "xtick.labelsize": TICK_PT,
    "ytick.labelsize": TICK_PT,
    "legend.fontsize": TICK_PT,
    "axes.linewidth": 0.65,
    "axes.edgecolor": GRAY,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.color": "#C6CFD1",
    "grid.linewidth": 0.45,
    "pdf.fonttype": 42,
})

# Pale probe colours keep the measured flowers visible. The colourbar uses the same map.
_probe_rgb = mpl.colormaps[PROB_CMAP](np.linspace(0, 1, 256))[:, :3]
PROBE_CMAP = ListedColormap(0.62 * _probe_rgb + 0.38, name="viridis_light")


def paper_size(fig, width_mm, height_mm):
    fig.set_size_inches(width_mm / 25.4, height_mm / 25.4)


def species_key(species_id):
    return Line2D(
        [], [], linestyle="none", label=SPECIES[species_id], marker=MARKERS[species_id],
        markersize=4.6, markerfacecolor=SPECIES_COLORS[species_id],
        markeredgecolor=INK, markeredgewidth=0.35,
    )


def _cell_edges(centers):
    midpoints = (centers[:-1] + centers[1:]) / 2
    return np.r_[2 * centers[0] - midpoints[0], midpoints, 2 * centers[-1] - midpoints[-1]]


def _region_borders(x_edges, y_edges, region):
    # Draw only shared edges where neighbouring cells have different labels.
    segments = []
    for row, col in zip(*np.nonzero(region[:, 1:] != region[:, :-1])):
        x = x_edges[col + 1]
        segments.append(((x, y_edges[row]), (x, y_edges[row + 1])))

    for row, col in zip(*np.nonzero(region[1:, :] != region[:-1, :])):
        y = y_edges[row + 1]
        segments.append(((x_edges[col], y), (x_edges[col + 1], y)))

    return segments


def draw_regions(ax, xx, yy, region):
    cmap = ListedColormap(REGION_COLORS)
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)
    ax.pcolormesh(xx, yy, region, shading="nearest", cmap=cmap, norm=norm, rasterized=True)

    x, y = xx[0], yy[:, 0]
    borders = _region_borders(_cell_edges(x), _cell_edges(y), region)
    ax.add_collection(LineCollection(borders, colors="#839395", linewidths=0.42))
    ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))


def mark_a(ax, *, label=True):
    for color, size in (("white", 5.8), (INK, 4.2)):
        ax.plot(
            *PROBE_A, linestyle="none", marker="s", markersize=size, markerfacecolor="none",
            markeredgecolor=color, markeredgewidth=0.9, zorder=5,
        )
    if not label:
        return
    ax.annotate(
        "A", PROBE_A, xytext=(4.5, 4), textcoords="offset points",
        fontsize=NOTE_PT, fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.65},
    )


def petal_axes(ax):
    ax.set(
        xlabel=LABELS[1], ylabel=LABELS[2],
        xticks=[1, 3, 5, 7], yticks=[0, 0.5, 1, 1.5, 2, 2.5],
    )
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))


def draw_flowers_2d(ax, X, y):
    for species_id, color in enumerate(SPECIES_COLORS):
        flowers = X[y == species_id]
        ax.scatter(
            *flowers.T, s=16, marker=MARKERS[species_id], facecolor=color,
            edgecolor="white", linewidth=0.35, zorder=3,
        )



def plot_regions(ax, xx, yy, region, X, y):
    paper_size(ax.figure, 88, 70)
    draw_regions(ax, xx, yy, region)
    draw_flowers_2d(ax, X, y)
    mark_a(ax)
    petal_axes(ax)
    ax.legend(
        handles=[species_key(k) for k in range(len(SPECIES))], loc="lower center",
        bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, handletextpad=0.03,
        columnspacing=0.8, borderaxespad=0, prop={"style": "italic", "size": TICK_PT},
    )


def probability_layer(ax, xx, yy, layer, style="bands"):
    if style == "bands":
        return ax.contourf(xx, yy, layer, levels=PROB_LEVELS, cmap=PROB_CMAP, vmin=0, vmax=1)
    if style == "cells":
        return ax.pcolormesh(xx, yy, layer, shading="nearest", cmap=PROB_CMAP,
                             vmin=0, vmax=1, rasterized=True)
    raise ValueError("style must be 'bands' or 'cells'")


def plot_probabilities(axes, xx, yy, probabilities, class_names, *, style="bands"):
    fig = axes[0].figure
    paper_size(fig, 180, 63)
    for k, (ax, name) in enumerate(zip(axes, class_names)):
        image = probability_layer(ax, xx, yy, probabilities[..., k], style)
        petal_axes(ax)
        ax.set(xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))
        ax.set_title(name, fontstyle="italic", pad=4)
        if k > 0:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        mark_a(ax, label=k == 1)

    ticks = PROB_LEVELS[::2] if style == "bands" else [0, 0.5, 1]
    bar = fig.colorbar(image, ax=list(axes), ticks=ticks, pad=0.022, fraction=0.04, aspect=22)
    bar.set_label("Class probability")
    bar.outline.set_linewidth(0.5)


def feature_axes(ax, X, view=CAMERA_VIEW, compact=False):
    for column, set_limits in zip(X.T, (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        margin = np.ptp(column) * 0.04
        set_limits(column.min() - margin, column.max() + margin)

    ax.set_proj_type("ortho")
    ax.view_init(elev=view[0], azim=view[1])
    ax.set_box_aspect((1.1, 1.16, 1))
    ax.set(xticks=[2, 2.8, 3.6], yticks=[3, 5, 7], zticks=[1, 1.5, 2, 2.5])
    labels = FEATURE_SYMBOLS if compact else LABELS
    for axis, label in zip((ax.xaxis, ax.yaxis, ax.zaxis), labels):
        axis.set_pane_color((0.966, 0.973, 0.974, 1))
        axis.line.set_color("#879398")
        axis.line.set_linewidth(0.6)
        axis.labelpad = -4 if compact else 2
        axis.set_label_text(label, fontsize=TICK_PT if compact else LABEL_PT)
        axis.set_tick_params(labelsize=NOTE_PT if compact else TICK_PT, pad=-2 if compact else 0)

    ax.grid(True)
    # Keep measured flowers visible in front of the surface or the synthetic probe cloud.
    ax.computed_zorder = False


def flowers_3d(ax, X, y, small=False):
    for species_id in (VERSICOLOR, VIRGINICA):
        flowers = X[y == species_id]
        ax.scatter(
            *flowers.T, marker=MARKERS[species_id], facecolors=SPECIES_COLORS[species_id],
            edgecolors=INK, linewidths=0.34, s=8 if small else 17, depthshade=False, zorder=5,
        )


def boundary_vertices(model, X):
    # A tie has zero logit: w2*x2 + w3*x3 + w4*x4 + intercept = 0.
    w2, w3, w4 = model.coef_[0]
    x2, x4 = np.meshgrid(
        [X[:, 0].min(), X[:, 0].max()], [X[:, 2].min(), X[:, 2].max()],
    )
    x3 = -(model.intercept_[0] + w2 * x2 + w4 * x4) / w3
    return x2, x3, x4


def tie_width(model, x2=3.0, x3=5.0):
    w2, w3, w4 = model.coef_[0]
    return float(-(model.intercept_[0] + w2 * x2 + w3 * x3) / w4)


def draw_boundary(ax, model, X, y, view=CAMERA_VIEW, compact=False):
    feature_axes(ax, X, view, compact)
    ax.plot_surface(
        *boundary_vertices(model, X), color="#78878A", edgecolor="#607174",
        linewidth=0.65, alpha=0.31, shade=False, zorder=1,
    )
    flowers_3d(ax, X, y, small=compact)
    ax.scatter(
        3.0, 5.0, tie_width(model), marker="D", s=20 if compact else 38,
        facecolor="white", edgecolor=INK, linewidth=1, depthshade=False, zorder=6,
    )


def probe_values(model, X, counts):
    coordinates = [np.linspace(v.min(), v.max(), n) for v, n in zip(X.T, counts)]
    grid = np.meshgrid(*coordinates, indexing="ij")
    points = np.stack(grid, axis=-1).reshape(-1, 3)
    column = list(model.classes_).index(VIRGINICA)
    return points, model.predict_proba(points)[:, column]


def draw_cloud(ax, model, X, y, counts=PROBE_GRID, view=CAMERA_VIEW, compact=False):
    feature_axes(ax, X, view, compact)
    points, probabilities = probe_values(model, X, counts)
    cloud = ax.scatter(
        *points.T, c=probabilities, cmap=PROBE_CMAP, vmin=0, vmax=1, marker="s",
        s=1.65 if compact else 3, linewidths=0, depthshade=False, zorder=1,
    )
    flowers_3d(ax, X, y, small=compact)
    return cloud


def _legend_panel(ax):
    fig = ax.figure
    paper_size(fig, 180, 99)
    ax.set_position([0.045, 0.09, 0.565, 0.89])
    panel = fig.add_axes([0.655, 0.13, 0.325, 0.74])
    panel.set_axis_off()
    panel.set(xlim=(0, 1), ylim=(0, 1))
    panel.text(0, 0.95, "Observed flowers", weight="bold", fontsize=HEADING_PT)
    panel.legend(
        handles=[species_key(VERSICOLOR), species_key(VIRGINICA)], loc="upper left",
        bbox_to_anchor=(-0.015, 0.9), frameon=False, borderaxespad=0, handlelength=1.2,
        prop={"style": "italic", "size": TICK_PT},
    )
    return panel


def plot_boundary_3d(ax, model, X, y):
    panel = _legend_panel(ax)
    draw_boundary(ax, model, X, y)
    swatch = Rectangle((0.008, 0.454), 0.075, 0.045, facecolor="#BBC4C5",
                       edgecolor="#758489", linewidth=0.6)
    panel.add_patch(swatch)
    panel.text(0.13, 0.475, "P(virginica) = 0.50", va="center")

    panel.plot(0.045, 0.305, marker="D", markersize=5, markerfacecolor="white", markeredgecolor=INK)
    panel.text(0.13, 0.305, "Boundary probe", va="center")



def plot_probability_3d(ax, model, X, y):
    panel = _legend_panel(ax)
    cloud = draw_cloud(ax, model, X, y)
    bar_ax = panel.inset_axes([0, 0.265, 0.84, 0.065])
    bar = ax.figure.colorbar(cloud, cax=bar_ax, orientation="horizontal", ticks=[0, 0.5, 1])
    bar.set_label("P(virginica)", labelpad=3)
    bar.outline.set_linewidth(0.5)


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")
