"""Fit the course's Iris models and render the six core figures plus a replay."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from replay import render_replay
from tasks import (
    SPECIES,
    plot_boundary_3d,
    plot_probabilities,
    plot_probability_3d,
    plot_regions,
)

DATA = Path(__file__).resolve().parent / "data"
MODEL_TITLES = {"logistic": "Logistic regression", "forest": "Random forest"}


def _compare_models(out, X, y, names, train, val, scaler, xx, yy, scaled_grid):
    jobs = []
    results = {}
    train_X, val_X = scaler.transform(X[train]), scaler.transform(X[val])
    probes = [[5.0, 1.2], [4.8, 1.8], [4.95, 1.7]]
    models = {
        "logistic": LogisticRegression(max_iter=500),
        "forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    for name, model in models.items():
        model.fit(train_X, y[train])
        p = model.predict_proba(scaled_grid)
        region = model.classes_[p.argmax(axis=1)].reshape(xx.shape)
        predicted = model.predict(val_X)
        wrong = val[predicted != y[val]]
        results[name] = {
            "correct": int(np.sum(predicted == y[val])),
            "total": len(val),
            "confusion_matrix": confusion_matrix(y[val], predicted, labels=model.classes_).tolist(),
            "errors": [
                {"row": int(index), "petal_cm": X[index].tolist(),
                 "observed": str(names[y[index]]), "predicted": str(names[label])}
                for index, label in zip(val, predicted) if y[index] != label
            ],
            "probes": [
                {"petal_cm": point, "probability": scores.tolist()}
                for point, scores in zip(probes, model.predict_proba(scaler.transform(probes)))
            ],
        }
        print(f"{name} validation: {results[name]['correct']}/{len(val)}")

        fig, ax = plt.subplots(figsize=(6.4, 4.75), layout="constrained")
        plot_regions(ax, xx, yy, region, X, y)
        ax.scatter(*X[wrong].T, s=95, facecolors="none", edgecolors="#111827",
                   linewidths=1.15, label="Validation error", zorder=4)
        ax.legend(loc="upper left", framealpha=0.95, fontsize=9)
        ax.set_title(MODEL_TITLES[name], loc="left", fontweight="bold")
        jobs.append((fig, f"{name}_regions"))

        fig, axes = plt.subplots(1, 3, figsize=(12, 3.65), layout="constrained", sharey=True)
        plot_probabilities(axes, xx, yy, p.reshape(*xx.shape, -1), names[model.classes_])
        fig.suptitle(MODEL_TITLES[name], fontweight="bold")
        jobs.append((fig, f"{name}_probabilities"))

    for fig, name in jobs:
        _save(fig, out, name)
    return results


def _save(fig, out, name):
    try:
        fig.savefig(out / f"{name}.png", dpi=190, facecolor="white")
    finally:
        plt.close(fig)
    print(f"SAVED {name}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--completed", action="store_true",
                        help="Verify that all required figures were written.")
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    scaled_grid = scaler.transform(np.column_stack([xx.ravel(), yy.ravel()]))
    scores = _compare_models(out, X, y, iris.target_names, train, val, scaler, xx, yy, scaled_grid)

    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    for name, draw in (("boundary_3d", plot_boundary_3d),
                       ("probability_3d", plot_probability_3d)):
        fig = plt.figure(figsize=(8.3, 5.4))
        ax = fig.add_subplot(projection="3d")
        fig.subplots_adjust(left=0.045, right=0.94, bottom=0.10, top=0.99)
        draw(ax, model3, X3, y3)
        _save(fig, out, name)

    coefficients = model3.coef_[0]
    tie_width = -(coefficients[:2] @ [3.0, 5.0] + model3.intercept_[0]) / coefficients[2]
    binary_probe = np.column_stack(([3.0] * 3, [5.0] * 3, [1.2, tie_width, 1.9]))
    binary = {
        "coefficients": coefficients.tolist(),
        "intercept": float(model3.intercept_[0]),
        "classes": [SPECIES[i] for i in model3.classes_],
        "probes_cm": binary_probe.tolist(),
        "virginica_probability": model3.predict_proba(binary_probe)[
            :, np.flatnonzero(model3.classes_ == SPECIES.index("virginica")).item()
        ].tolist(),
    }
    replay = render_replay(plt, out, DATA, (xx, yy, scaled_grid), X, y, train, val, scaler)
    metrics = {"class_order": SPECIES, "validation": scores, "binary": binary, "replay": replay}
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    if args.completed:
        names = ("logistic_regions.png", "logistic_probabilities.png", "forest_regions.png",
                 "forest_probabilities.png", "boundary_3d.png", "probability_3d.png",
                 "learning_replay.png", "learning_replay.gif", "metrics.json")
        missing = [name for name in names if not (out / name).is_file()]
        if missing:
            parser.exit(1, f"Missing outputs: {', '.join(missing)}\n")
        print("Verified six core images, replay PNG and GIF, and metrics.json.")


if __name__ == "__main__":
    main()
