"""Compose the report figures with shared axes, legends, and probability scales."""

import matplotlib.pyplot as plt

import tasks as style

MODEL_NAMES = {"logistic": "Logistic regression", "forest": "Random forest"}


def species_legend(fig, groups, anchor):
    fig.legend(handles=[style.species_key(i) for i in groups], loc="center",
               bbox_to_anchor=anchor, ncol=len(groups), frameon=False,
               handlelength=1, handletextpad=.35, columnspacing=1.8,
               prop={"style": "italic", "size": style.TICK_PT})


def regions_by_model(xx, yy, fields, X, y):
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True)
    style.paper_size(fig, 180, 77)
    fig.subplots_adjust(left=.085, right=.985, bottom=.20, top=.78, wspace=.10)
    for ax, (key, name) in zip(axes, MODEL_NAMES.items()):
        regions, _ = fields[key]
        style.draw_regions(ax, xx, yy, regions)
        style.draw_flowers_2d(ax, X, y)
        style.petal_axes(ax)
        ax.set(xlabel="", ylabel="")
        ax.set_title(name, fontsize=style.LABEL_PT, pad=3)
    axes[0].set_ylabel(style.LABELS[2])
    fig.supxlabel(style.LABELS[1], x=.535, y=.019, fontsize=style.LABEL_PT)
    species_legend(fig, range(len(style.SPECIES)), (.535, .962))
    return fig


def probabilities_by_model(xx, yy, fields, class_orders):
    fig, axes = plt.subplots(2, 3, sharex=True, sharey=True)
    style.paper_size(fig, 180, 104)
    fig.subplots_adjust(left=.185, right=.873, bottom=.145, top=.92, wspace=.08, hspace=.12)
    for row, (key, name) in enumerate(MODEL_NAMES.items()):
        _, probabilities = fields[key]
        order = list(class_orders[key])
        for group, ax in enumerate(axes[row]):
            layer = probabilities[..., order.index(group)]
            image = style.probability_layer(ax, xx, yy, layer)
            style.petal_axes(ax)
            ax.set(xlabel="", ylabel="", xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),
                   yticks=[0, 1, 2])
            style.mark_a(ax, label=(row == 0 and group == 1))
            if row == 0:
                ax.set_title(style.SPECIES[group], fontstyle="italic", fontsize=style.LABEL_PT, pad=5)
        pos = axes[row, 0].get_position()
        fig.text(.097, (pos.y0 + pos.y1) / 2, name.replace(" ", "\n"),
                 ha="center", va="center", fontsize=style.TICK_PT)
    fig.supylabel(style.LABELS[2], x=.005, y=.525, fontsize=style.LABEL_PT)
    fig.supxlabel(style.LABELS[1], x=.529, y=.012, fontsize=style.LABEL_PT)
    cax = fig.add_axes([.894, .195, .014, .675])
    bar = fig.colorbar(image, cax=cax, ticks=[0, .5, 1])
    bar.set_label("Class probability", labelpad=3)
    bar.outline.set_linewidth(.5)
    return fig


def spatial_pair(model, X, y):
    fig = plt.figure()
    style.paper_size(fig, 180, 92)
    left = fig.add_axes([.052, .235, .435, .69], projection="3d")
    right = fig.add_axes([.535, .235, .435, .69], projection="3d")
    style.draw_boundary(left, model, X, y)
    cloud = style.draw_cloud(right, model, X, y)
    for x, letter in ((.05, "a"), (.54, "b")):
        fig.text(x, .955, letter, va="top", weight="bold", fontsize=style.HEADING_PT)
    species_legend(fig, (style.VERSICOLOR, style.VIRGINICA), (.27, .085))
    cax = fig.add_axes([.745, .095, .17, .024])
    bar = fig.colorbar(cloud, cax=cax, orientation="horizontal", ticks=[0, .5, 1])
    bar.ax.tick_params(labelsize=style.NOTE_PT, length=2, pad=1)
    bar.outline.set_linewidth(.5)
    fig.text(.725, .108, r"$P(\mathit{virginica})$", ha="right", va="center", fontsize=style.TICK_PT)
    return fig
