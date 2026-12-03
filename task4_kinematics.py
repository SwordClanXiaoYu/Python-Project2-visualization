"""Track the separating plane of the three-feature Iris model during training."""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.datasets import load_iris

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

import tasks as style
import task4_story as story

EPOCHS, STEP, L2 = 200, 2.0, 0.01
FOCUS = 50
LINE, ACCENT, GUIDE = story.FINAL_EDGE, style.INK, "#B8C5CA"
DEFAULT_OUT = Path(__file__).resolve().parent / "outputs" / "task4"


@dataclass
class Trace:
    epoch: np.ndarray
    center: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    loss: np.ndarray
    normal: np.ndarray
    offset: np.ndarray
    azimuth: np.ndarray
    elevation: np.ndarray
    turn: np.ndarray


def angle_between(u, v):
    """Angle in degrees, stable even when the unit normals nearly coincide."""
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=-1), (u * v).sum(axis=-1)))


def binary_flowers():
    features, species = load_iris(return_X_y=True)
    mask = species != 0
    return features[mask, 1:4], species[mask]


def train_trace():
    x, species = binary_flowers()
    y = (species == style.VIRGINICA).astype(float)
    center = x.mean(axis=0)
    x = x - center

    w, b = np.zeros(x.shape[1]), 0.0
    weights, biases, losses = [], [], []
    for _ in range(EPOCHS):
        logits = x @ w + b
        residual = np.exp(-np.logaddexp(0, -logits)) - y
        w = w - STEP * (x.T @ residual / len(y) + L2 * w)
        b = b - STEP * residual.mean()
        weights.append(w)
        biases.append(b)
        losses.append(np.logaddexp(0, (1 - 2 * y) * (x @ w + b)).mean())

    weights, bias = np.asarray(weights), np.asarray(biases)
    norm = np.linalg.norm(weights, axis=1)
    normal = weights / norm[:, None]
    nx, ny, nz = normal.T
    # The initial zero weights have no plane normal; the first turn ends at epoch 2.
    turn = np.r_[np.nan, angle_between(normal[:-1], normal[1:])]
    return Trace(
        epoch=np.arange(1, EPOCHS + 1), center=center, weights=weights, bias=bias,
        loss=np.asarray(losses), normal=normal, offset=-bias / norm,
        azimuth=np.degrees(np.unwrap(np.arctan2(ny, nx))),
        elevation=np.degrees(np.arctan2(nz, np.hypot(nx, ny))), turn=turn,
    )


def write_csv(trace, path):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "epoch", "w2", "w3", "w4", "bias_centered", "bias_original", "mean_cross_entropy",
            "azimuth_deg", "elevation_deg", "signed_offset_cm", "turn_deg_per_epoch",
        ))
        for i, epoch in enumerate(trace.epoch):
            values = (
                *trace.weights[i], trace.bias[i], trace.bias[i] - trace.weights[i] @ trace.center,
                trace.loss[i], trace.azimuth[i], trace.elevation[i], trace.offset[i], trace.turn[i],
            )
            writer.writerow([epoch, *(f"{v:.12g}" if np.isfinite(v) else "" for v in values)])


def highlight(ax, x, y):
    ax.plot(x, y, "D", ms=5.2, mfc="white", mec=ACCENT, mew=1.05, zorder=5)


def note(ax, xy, text, offset, align="left", color=style.INK):
    ax.annotate(text, xy, xytext=offset, textcoords="offset points", ha=align,
                color=color, fontsize=style.NOTE_PT, zorder=6)


def epoch_panel(ax, trace, values):
    ax.axvline(FOCUS, color=GUIDE, lw=0.7, ls=(0, (2, 3)), zorder=1)
    ax.plot(trace.epoch, values, color=LINE, lw=1.65, zorder=3)
    highlight(ax, FOCUS, values[FOCUS - 1])
    ax.set(xlabel="Training epoch, $t$", xlim=(0, EPOCHS + 4), xticks=[0, 50, 100, 150, 200])


def orientation_panel(ax, trace):
    x, y = trace.azimuth, trace.elevation
    ax.plot(x, y, color=LINE, lw=1.4)
    every_tenth = (trace.epoch % 10 == 0) & (trace.epoch < EPOCHS)
    ax.plot(x[every_tenth], y[every_tenth], "o", color=LINE, ms=2.8)
    for i in (4, 20):
        ax.annotate("", (x[i + 2], y[i + 2]), (x[i], y[i]),
                    arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.15,
                                    mutation_scale=10, shrinkA=0, shrinkB=0))
    ax.plot(x[0], y[0], "o", ms=4.8, mfc="white", mec=LINE, mew=1.2)
    ax.plot(x[-1], y[-1], "s", ms=4.5, color=LINE)
    highlight(ax, x[FOCUS - 1], y[FOCUS - 1])
    note(ax, (x[0], y[0]), "$t=1$", (6, -2))
    note(ax, (x[-1], y[-1]), "$t=200$", (-4, 7), "right")
    ax.set(xlabel=r"Azimuth, $\theta$ (°)", ylabel=r"Elevation, $\phi$ (°)",
           xlim=(79.5, 105.3), ylim=(26.7, 42.8), xticks=[80, 85, 90, 95, 100, 105],
           yticks=[28, 32, 36, 40])


def position_panel(ax, trace):
    epoch_panel(ax, trace, trace.offset)
    ax.grid(False, axis="y")
    ax.axhline(0, color=style.GRAY, lw=.7)
    ax.set(ylabel="Signed offset, $d_t$ (cm)", ylim=(-.0235, .0025),
           yticks=[-.020, -.015, -.010, -.005, 0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.3f}".replace("-", "−")))

    i = int(np.argmin(trace.offset))
    t_min, minimum = trace.epoch[i], trace.offset[i]
    min_marker = dict(marker="o", ms=5, mfc=style.INK, mec="white", mew=.65, zorder=6)
    ax.plot(t_min, minimum, **min_marker)
    note(ax, (t_min, minimum), f"$t={t_min}$", (6, -10))

    # Keep the original units and show individual epochs, without fitting a smooth trough.
    zoom = ax.inset_axes([.54, .47, .43, .31])
    window = np.abs(trace.epoch - t_min) <= 10
    t, d = trace.epoch[window], trace.offset[window]
    zoom.plot(t, d, color=LINE, lw=.85, marker=".", ms=2.6)
    if t[0] <= FOCUS <= t[-1]:
        highlight(zoom, FOCUS, d[t == FOCUS].item())
    zoom.plot(t_min, minimum, **min_marker)
    pad = .15 * np.ptp(d)
    zoom.set(xlim=(t[0] - 1.5, t[-1] + 1.5), ylim=(minimum - pad, d.max() + pad),
             xticks=[t[0], t_min, t[-1]])
    zoom.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 4, 5, 10]))
    zoom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.5f}".replace("-", "−")))
    zoom.spines[["top", "right"]].set_visible(False)
    zoom.tick_params(labelsize=style.NOTE_PT, length=2.2, pad=1.8)



def draw_figure(trace):
    fig, ((loss, direction), (position, rotation)) = plt.subplots(2, 2)
    style.paper_size(fig, 180, 137)
    fig.subplots_adjust(left=.115, right=.975, top=.935, bottom=.095, wspace=.43, hspace=.55)
    for ax, letter in zip(fig.axes, "abcd"):
        ax.set_title(letter, loc="left", fontweight="bold", pad=5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(pad=3)
        ax.grid(axis="y", color="#E1E6E7", lw=.5)
        ax.set_axisbelow(True)

    epoch_panel(loss, trace, trace.loss)
    loss.set(ylabel="Mean cross-entropy", ylim=(.15, .51), yticks=[.2, .3, .4, .5])
    orientation_panel(direction, trace)

    position_panel(position, trace)

    epoch_panel(rotation, trace, trace.turn)
    rotation.set_yscale("log")
    rotation.set(ylabel="Turn (°/epoch)", ylim=(.001, 2))
    rotation.yaxis.set_major_locator(FixedLocator([.001, .01, .1, 1]))
    rotation.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    rotation.yaxis.set_minor_locator(NullLocator())
    return fig


def save_figure(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=320)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    trace = train_trace()
    write_csv(trace, out / "plane_trace.csv")
    save_figure(draw_figure(trace), out, "plane_kinematics")

    flowers, species = binary_flowers()
    predicted, switches, changed = story.predictions_over_time(trace, flowers)
    story.write_switches(out / "prediction_switches.csv", trace, flowers, species, predicted, switches, changed)
    fig = story.draw_story(trace, flowers, species, FOCUS, predicted, switches, changed)
    save_figure(fig, out, "boundary_in_motion")


if __name__ == "__main__":
    main()
