"""Show which observed flowers a moving Iris decision boundary reclassifies."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import tasks as style

FIRST_STYLE = (0, (3.5, 2.0))
FINAL_EDGE = "#465D64"


def predictions_over_time(trace, flowers):
    scores = (flowers - trace.center) @ trace.weights.T + trace.bias
    predicted = np.where(scores > 0, style.VIRGINICA, style.VERSICOLOR)
    switches = [np.flatnonzero(row[1:] != row[:-1]) + 1 for row in predicted]
    changed = sorted((i for i, hits in enumerate(switches) if hits.size),
                     key=lambda i: switches[i][-1])
    return predicted, switches, changed


def write_switches(path, trace, flowers, species, predicted, switches, changed):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("flower", "x2_cm", "x3_cm", "x4_cm", "observed", "prediction_start",
                         "prediction_end", "switch_epochs", "q_start", "q_end"))
        for number, i in enumerate(changed, 1):
            score = trace.weights[[0, -1]] @ (flowers[i] - trace.center) + trace.bias[[0, -1]]
            q = np.exp(-np.logaddexp(0, -score))
            writer.writerow((f"F{number}", *flowers[i], style.SPECIES[species[i]],
                             *[style.SPECIES[j] for j in predicted[i, [0, -1]]],
                             ";".join(str(trace.epoch[j]) for j in switches[i]), *q))


def plane_corners(trace, index, flowers):
    low, high = flowers.min(axis=0), flowers.max(axis=0)
    x = np.array([low[0], high[0], high[0], low[0]])
    z = np.array([low[2], low[2], high[2], high[2]])
    w2, w3, w4 = trace.weights[index]
    c2, c3, c4 = trace.center
    y = c3 - (w2 * (x - c2) + w4 * (z - c4) + trace.bias[index]) / w3
    return np.column_stack((x, y, z))


def spatial_panel(ax, trace, flowers, species, selected):
    style.feature_axes(ax, flowers, compact=True)
    for axis, symbol in zip((ax.xaxis, ax.yaxis, ax.zaxis), style.FEATURE_SYMBOLS):
        axis.set_label_text(f"{symbol} (cm)", fontsize=style.TICK_PT)
    first, last = (plane_corners(trace, i, flowers) for i in (0, -1))
    ax.add_collection3d(Poly3DCollection([last], facecolors=(.46, .55, .56, .30),
                                          edgecolors=FINAL_EDGE, linewidths=.85, zorder=1))
    ax.plot(*np.vstack((first, first[0])).T, color=style.INK, ls=FIRST_STYLE, lw=1.1, zorder=3)
    style.flowers_3d(ax, flowers, species, small=True)
    ax.scatter(*flowers[selected], s=58, marker="o", facecolors="none", edgecolors=style.INK,
               linewidths=1.05, depthshade=False, zorder=6)


def slice_boundary(trace, index, width, length):
    w2, w3, w4 = trace.weights[index]
    c2, c3, c4 = trace.center
    return c4 - (w2 * (width - c2) + w3 * (length - c3) + trace.bias[index]) / w4


def slice_panel(ax, trace, flowers, species, selected, label):
    width = flowers[selected, 0]
    inside = np.isclose(flowers[:, 0], width)
    points = flowers[inside]
    length = np.linspace(flowers[:, 1].min() - .1, flowers[:, 1].max() + .1, 401)
    bottom, top = .95, 2.55
    first, last = (slice_boundary(trace, j, width, length) for j in (0, -1))
    ax.set_facecolor(style.REGION_COLORS[style.VERSICOLOR])
    boundary = np.clip(last, bottom, top)
    ax.fill_between(length, boundary, top, color=style.REGION_COLORS[style.VIRGINICA], lw=0)
    ax.fill_between(length, np.clip(first, bottom, top), boundary, facecolor="none",
                    edgecolor="#859698", lw=0, hatch="/////")
    ax.plot(length, first, color=style.INK, ls=FIRST_STYLE, lw=1.15)
    ax.plot(length, last, color=FINAL_EDGE, lw=1.6)
    for group in (style.VERSICOLOR, style.VIRGINICA):
        local = points[species[inside] == group]
        ax.scatter(local[:, 1], local[:, 2], marker=style.MARKERS[group], s=20,
                   facecolors=style.SPECIES_COLORS[group], edgecolors=style.INK, lw=.35, zorder=4)
    target = flowers[selected, 1:]
    ax.scatter(*target, s=61, marker="o", facecolors="none", edgecolors=style.INK, lw=1, zorder=5)
    ax.annotate(label, target, xytext=(-18, 9), textcoords="offset points", ha="right", weight="bold",
                arrowprops=dict(arrowstyle="-", lw=.7, color=style.INK, shrinkB=4), zorder=6)
    ax.set(xlim=(length[0], length[-1]), ylim=(bottom, top), xticks=[3, 4, 5, 6, 7], yticks=[1, 1.5, 2, 2.5],
           xlabel=style.LABELS[1], ylabel=style.LABELS[2])


def loss_panel(ax, trace, focus):
    j = focus - 1
    ax.axvline(focus, color=style.GRAY, ls=":", lw=.75)
    ax.plot(trace.epoch, trace.loss, color=style.INK, lw=1.65)
    ax.plot(focus, trace.loss[j], "D", ms=4.5, mfc="white", mec=style.INK, mew=1)
    ax.set(ylabel="Mean cross-entropy", ylim=(.15, .5), yticks=[.2, .3, .4, .5])
    ax.grid(axis="y", color="#E0E6E6", lw=.5)
    ax.set_axisbelow(True)


def prediction_panel(ax, trace, predicted, switches, changed):
    for row, i in enumerate(changed):
        cuts = np.r_[0, switches[i], len(trace.epoch)]
        for start, stop in zip(cuts[:-1], cuts[1:]):
            color = style.SPECIES_COLORS[predicted[i, start]]
            ax.add_patch(Rectangle((trace.epoch[start] - .5, row - .33), stop - start, .66,
                                   facecolor=color, edgecolor="none"))
        end_class = predicted[i, -1]
        ax.plot(trace.epoch[-1] - 4, row, marker=style.MARKERS[end_class], ms=3.8,
                mfc="white", mec="none")
        for j in switches[i]:
            epoch = trace.epoch[j]
            ax.plot(epoch - .5, row, "|", ms=7.5, mew=1.1, color="white", zorder=3)
            ax.annotate(str(epoch), (epoch - .5, row), xytext=(3.5, 0), textcoords="offset points",
                        fontsize=style.NOTE_PT, weight="bold", color="white", va="center")
    ax.set(ylim=(len(changed) - .45, -.55), yticks=range(len(changed)),
           yticklabels=[f"F{i}" for i in range(1, len(changed) + 1)])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)


def draw_story(trace, flowers, species, focus, predicted, switches, changed):
    fig = plt.figure()
    style.paper_size(fig, 180, 135)
    spatial = fig.add_axes([.012, .49, .47, .46], projection="3d")
    section = fig.add_axes([.61, .565, .35, .326])
    loss = fig.add_axes([.098, .108, .35, .25])
    lanes = fig.add_axes([.61, .108, .35, .25])
    latest = changed[-1]
    for x, y, letter in ((.03, .958, "a"), (.535, .958, "b"),
                         (.03, .395, "c"), (.535, .395, "d")):
        fig.text(x, y, letter, fontsize=style.HEADING_PT, weight="bold", va="top")
    section.set_title(rf"$x_2 = {flowers[latest, 0]:.1f}$ cm", fontsize=style.LABEL_PT, pad=3)

    spatial_panel(spatial, trace, flowers, species, latest)
    slice_panel(section, trace, flowers, species, latest, f"F{len(changed)}")
    loss_panel(loss, trace, focus)
    prediction_panel(lanes, trace, predicted, switches, changed)
    for ax in (loss, lanes):
        ax.set(xlim=(0, len(trace.epoch) + 2), xticks=[0, 50, 100, 150, 200], xlabel="Training epoch, $t$")
        ax.spines[["top", "right"]].set_visible(False)
    handles = [style.species_key(i) for i in (style.VERSICOLOR, style.VIRGINICA)]
    handles += [Line2D([], [], color=style.INK, ls=FIRST_STYLE, label="Epoch 1"),
                Line2D([], [], color=FINAL_EDGE, label=f"Epoch {trace.epoch[-1]}")]
    legend = fig.legend(handles=handles, loc="center", bbox_to_anchor=(.50, .445), ncol=4,
                        handlelength=1.7, handletextpad=.45, columnspacing=1.4, frameon=False)
    for text in legend.get_texts()[:2]:
        text.set_fontstyle("italic")
    return fig
