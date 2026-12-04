"""Plot training and validation error across polynomial model complexity.

Run from the project root with: python examples/bias_variance.py
Repeated random holdouts produce the error bars; the plot is saved in docs/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from regscratch import LinearRegression, StandardScaler, polynomial_features
from regscratch.metrics import mse
from regscratch.model_selection import train_test_split


OUT = Path(__file__).resolve().parent.parent / "docs"


def repeated_split_errors(n_repeats=30, max_degree=15, sample_count=90, seed=0):
    """Return polynomial degrees and repeated-split train/validation MSEs."""
    if n_repeats < 1 or max_degree < 1 or sample_count < 4:
        raise ValueError("use positive repeats/degrees and at least four samples")

    rng = np.random.default_rng(seed)
    x = rng.uniform(-3.0, 3.0, size=(sample_count, 1))
    y = np.sin(x[:, 0]) + rng.normal(scale=0.3, size=sample_count)
    degrees = np.arange(1, max_degree + 1)
    train_errors = np.empty((n_repeats, max_degree), dtype=float)
    validation_errors = np.empty_like(train_errors)

    for repeat in range(n_repeats):
        X_train, X_validation, y_train, y_validation = train_test_split(
            x, y, test_size=0.3, seed=seed + repeat + 1
        )
        for column, degree in enumerate(degrees):
            train_features = polynomial_features(X_train, int(degree))
            validation_features = polynomial_features(X_validation, int(degree))
            scaler = StandardScaler().fit(train_features)
            train_scaled = scaler.transform(train_features)
            validation_scaled = scaler.transform(validation_features)
            model = LinearRegression(method="normal").fit(train_scaled, y_train)
            train_errors[repeat, column] = mse(y_train, model.predict(train_scaled))
            validation_errors[repeat, column] = mse(
                y_validation, model.predict(validation_scaled)
            )

    return degrees, train_errors, validation_errors


def main():
    degrees, train_errors, validation_errors = repeated_split_errors()
    train_mean = train_errors.mean(axis=0)
    validation_mean = validation_errors.mean(axis=0)
    train_std = train_errors.std(axis=0, ddof=1)
    validation_std = validation_errors.std(axis=0, ddof=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(degrees, train_mean, marker="o", label="training MSE")
    ax.fill_between(degrees, train_mean - train_std, train_mean + train_std, alpha=0.15)
    ax.plot(degrees, validation_mean, marker="o", label="validation MSE")
    ax.fill_between(
        degrees, validation_mean - validation_std,
        validation_mean + validation_std, alpha=0.15,
    )
    ax.set(title="Bias–variance tradeoff across polynomial degrees",
           xlabel="Polynomial degree", ylabel="Mean squared error",
           xticks=degrees)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.25)
    ax.legend(title="Mean ± 1 standard deviation across splits")
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "bias_variance.png", dpi=150)
    plt.close(fig)

    best_degree = int(degrees[np.argmin(validation_mean)])
    print(f"Lowest mean validation MSE: degree {best_degree} "
          f"({validation_mean[best_degree - 1]:.4f})")
    print("Saved docs/bias_variance.png")


if __name__ == "__main__":
    main()
