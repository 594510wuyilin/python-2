"""Replay saved linear-model parameters and cross-check the course accuracy log."""

import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D

from tasks import CLASS_COLORS, MARKERS, SPECIES, draw_frame

KEY_EPOCHS = (0, 15, 300)
FRAME_EPOCHS = sorted(set(range(0, 301, 5)) | {1, 2, 3})


def render_replay(plt, out, data, grid, X, y, train, val, scaler):
    with np.load(data / "learning_states.npz", allow_pickle=False) as states:
        weights, biases = states["weights"], states["biases"]
    if weights.shape != (301, 2, 3) or biases.shape != (301, 3):
        raise ValueError("The replay requires 301 saved 2-feature, 3-class states.")

    scaled_X = scaler.transform(X)
    predicted = (np.einsum("nd,edc->enc", scaled_X, weights) + biases[:, None]).argmax(axis=2)
    matches = predicted == y
    epochs = np.arange(len(weights))
    train_acc = matches[:, train].mean(axis=1)
    val_acc = matches[:, val].mean(axis=1)
    recorded = np.loadtxt(data / "learning_history.csv", delimiter=",", skiprows=1)
    if recorded.shape != (len(epochs), 3) or not np.allclose(
        recorded, np.column_stack((epochs, train_acc, val_acc)), rtol=0, atol=1e-12
    ):
        raise ValueError("Recomputed replay accuracy does not match learning_history.csv.")

    def draw_epoch(ax, epoch):
        draw_frame(ax, (weights[epoch], biases[epoch]), grid, grid[0].shape, X, y)
        ax.get_legend().remove()
        ax.set_title(f"Epoch {epoch}  |  Val. {val_acc[epoch]:.1%}", fontsize=10, loc="left")

    def accuracy(ax):
        ax.plot(epochs, 100 * train_acc, label="Training", color="#006f82", linewidth=1.7)
        ax.plot(epochs, 100 * val_acc, label="Validation", color="#a54a08", linewidth=1.6)
        ax.set(xlabel="Epoch", ylabel="Accuracy (%)", xlim=(-4, 304), ylim=(20, 101))
        ax.set_axisbelow(True)
        ax.grid(alpha=0.22, linewidth=0.5)
        ax.legend(loc="lower right", framealpha=0.95, fontsize=9)

    fig = plt.figure(figsize=(10, 6), layout="constrained")
    layout = fig.add_gridspec(3, 3, height_ratios=(2.55, 0.33, 2.05))
    for column, epoch in enumerate(KEY_EPOCHS):
        ax = fig.add_subplot(layout[0, column])
        draw_epoch(ax, epoch)
        if column:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
    legend_ax = fig.add_subplot(layout[1, :])
    legend_ax.axis("off")
    legend_ax.legend(
        handles=[Line2D([], [], marker=marker, color=color, linestyle="none", label=name)
                 for name, color, marker in zip(SPECIES, CLASS_COLORS, MARKERS)],
        loc="center", ncol=3, frameon=False, fontsize=9,
    )
    ax = fig.add_subplot(layout[2, :])
    accuracy(ax)
    ax.scatter(KEY_EPOCHS, 100 * val_acc[list(KEY_EPOCHS)], color="#a54a08",
               edgecolor="white", linewidth=0.6, zorder=4)
    fig.savefig(out / "learning_replay.png", dpi=190, facecolor="white")
    plt.close(fig)

    fig, (map_ax, curve_ax) = plt.subplots(1, 2, figsize=(8.7, 3.7))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.17, top=0.88, wspace=0.34)
    accuracy(curve_ax)
    marker, = curve_ax.plot([], [], "o", color="#a54a08", markeredgecolor="white", zorder=4)

    def refresh(epoch):
        map_ax.clear()
        draw_frame(map_ax, (weights[epoch], biases[epoch]), grid, grid[0].shape, X, y)
        map_ax.legend(loc="upper left", fontsize=7.5)
        map_ax.set_title(f"Epoch {epoch:03d}  |  Val. {val_acc[epoch]:.1%}", loc="left")
        marker.set_data([epoch], [100 * val_acc[epoch]])

    animation = FuncAnimation(fig, refresh, frames=FRAME_EPOCHS, interval=125, repeat=True)
    animation.save(out / "learning_replay.gif", writer=PillowWriter(fps=8), dpi=85)
    plt.close(fig)
    print(f"SAVED replay PNG and GIF ({len(FRAME_EPOCHS)} frames); verified {len(epochs)} epochs.")

    return {
        "epochs_verified": len(epochs),
        "gif_frames": len(FRAME_EPOCHS),
        "snapshots": [
            {"epoch": epoch, "train_correct": int(matches[epoch, train].sum()),
             "validation_correct": int(matches[epoch, val].sum())}
            for epoch in KEY_EPOCHS
        ],
        "peak_validation_correct": int(matches[:, val].sum(axis=1).max()),
        "first_peak_epoch": int(val_acc.argmax()),
    }
