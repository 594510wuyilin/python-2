"""Matplotlib views for the fitted Iris classifiers and saved replay states."""

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from matplotlib.patches import Patch

SPECIES = ("setosa", "versicolor", "virginica")
CLASS_COLORS = ("#00778b", "#c36413", "#6539a0")
REGION_COLORS = ListedColormap(("#cceaf0", "#fae3c6", "#e7dcf4"))
MARKERS = ("o", "^", "s")
CLASS_LEVELS = np.arange(4) - 0.5
PROB_LEVELS = np.linspace(0, 1, 21)
PROB_TICKS = np.linspace(0, 1, 5)
PROB_NORM = Normalize(0, 1)
AXES_3D = ("Sepal width (cm)", "Petal length (cm)", "Petal width (cm)")
LIMITS_3D = ((1.9, 3.9), (2.8, 7.1), (0.9, 2.65))


def _petal_axes(ax, xx, yy):
    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)",
           xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),
           xticks=np.arange(1, 8), yticks=np.arange(0, 2.6, 0.5))
    ax.set_axisbelow(True)
    ax.grid(color="#475569", alpha=0.16, linewidth=0.45)


def plot_regions(ax, xx, yy, region, X, y):
    """Use background for predicted species and markers for measured species."""
    ax.pcolormesh(xx, yy, region, cmap=REGION_COLORS, shading='nearest',
                  norm=BoundaryNorm(CLASS_LEVELS, REGION_COLORS.N))
    for label, (name, color, marker) in enumerate(zip(SPECIES, CLASS_COLORS, MARKERS)):
        points = X[y == label]
        ax.scatter(*points.T, s=22, c=color, marker=marker,
                   edgecolors="white", linewidths=0.5, label=name, zorder=3)
    _petal_axes(ax, xx, yy)
    ax.legend(loc="upper left", framealpha=0.95)


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Plot the model probability for each column with a shared color scale."""
    for column, (ax, name) in enumerate(zip(axes, class_names)):
        image = ax.contourf(xx, yy, probabilities[..., column],
                            levels=PROB_LEVELS, cmap="cividis", norm=PROB_NORM)
        _petal_axes(ax, xx, yy)
        ax.set_title(name, loc="left", fontweight="bold")
    for ax in axes[1:]:
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)
    axes[0].figure.colorbar(image, ax=list(axes), ticks=PROB_TICKS,
                           label="Class probability", fraction=0.035, pad=0.025)


def _configure_3d(ax):
    ax.set(xlim=LIMITS_3D[0], ylim=LIMITS_3D[1], zlim=LIMITS_3D[2],
           xticks=(2.0, 2.5, 3.0, 3.5), yticks=(3, 4, 5, 6, 7),
           zticks=(1.0, 1.5, 2.0, 2.5))
    ax.set_xlabel(AXES_3D[0], labelpad=8)
    ax.set_ylabel(AXES_3D[1], labelpad=10)
    ax.set_zlabel(AXES_3D[2], labelpad=8)
    ax.set_box_aspect((1.0, 1.35, 0.85))
    ax.view_init(elev=23, azim=-48)
    ax.set_proj_type("ortho")


def _binary_samples(ax, X, y, filled):
    for label in (1, 2):
        points = X[y == label]
        ax.scatter(*points.T, s=24, marker=MARKERS[label],
                   facecolors=CLASS_COLORS[label] if filled else "none",
                   edgecolors=CLASS_COLORS[label] if filled else "#182131",
                   linewidths=0.8, depthshade=False, label=SPECIES[label])


def plot_boundary_3d(ax, model, X, y):
    """Plot the portion of the zero-logit plane inside the display volume."""
    weights = model.coef_[0]
    # Solve along the strongest coefficient to avoid dividing by a small slope.
    solved = int(np.argmax(np.abs(weights)))
    if weights[solved] == 0:
        raise ValueError("A constant binary score has no unique decision plane.")
    first, second = [axis for axis in range(3) if axis != solved]
    u, v = np.meshgrid(np.linspace(*LIMITS_3D[first], 111),
                       np.linspace(*LIMITS_3D[second], 111))
    value = -(weights[first] * u + weights[second] * v + model.intercept_[0])
    value /= weights[solved]
    lower, upper = LIMITS_3D[solved]
    coords = [None, None, None]
    coords[first], coords[second] = u, v
    coords[solved] = np.where((lower <= value) & (value <= upper), value, np.nan)
    color = "#6287a0"
    ax.plot_surface(*coords, color=color, alpha=0.44, shade=False,
                    linewidth=0, rstride=2, cstride=2)
    _binary_samples(ax, X, y, filled=True)
    _configure_3d(ax)
    handles, _ = ax.get_legend_handles_labels()
    handles.insert(0, Patch(facecolor=color, alpha=0.44, label="P(virginica) = 0.5"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.98))


def plot_probability_3d(ax, model, X, y):
    """Color a regular 3D probe grid by the virginica probability."""
    coordinates = [np.linspace(*limits, count) for limits, count in
                   zip(LIMITS_3D, (11, 15, 11))]
    probes = np.column_stack([a.ravel() for a in np.meshgrid(*coordinates, indexing="ij")])
    virginica_column = np.flatnonzero(model.classes_ == SPECIES.index("virginica")).item()
    q = model.predict_proba(probes)[:, virginica_column]
    dots = ax.scatter(*probes.T, c=q, s=11, cmap="RdBu_r", norm=PROB_NORM,
                      alpha=0.78, linewidths=0, depthshade=False)
    _binary_samples(ax, X, y, filled=False)
    _configure_3d(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.98), title="Measured flowers")
    ax.figure.colorbar(dots, ax=ax, shrink=0.64, fraction=0.05, pad=0.19,
                       ticks=PROB_TICKS, label="P(virginica)")


def draw_frame(ax, state, grid, shape, X, y):
    """Replay a saved (W, b) state on the fixed grid in raw plotting units."""
    xx, yy, scaled_grid = grid
    weights, biases = state
    region = (scaled_grid @ weights + biases).argmax(axis=1).reshape(shape)
    plot_regions(ax, xx, yy, region, X, y)
