"""Compare closed-form and gradient-descent OLS solvers.

Run from the project root with: python examples/convergence.py
The script saves two convergence plots in docs/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from regscratch import LinearRegression, StandardScaler


OUT = Path(__file__).resolve().parent.parent / "docs"
OUT.mkdir(exist_ok=True)


def make_data():
    """Create one regression problem with deliberately different scales."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 3)) * np.array([0.1, 1.0, 10.0])
    y = X @ np.array([5.0, -2.0, 0.3]) + 3.0 + rng.normal(scale=0.2, size=120)
    return X, y


def mean_squared_error(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def main():
    X, y = make_data()
    X_scaled = StandardScaler().fit_transform(X)

    # Compare the two solvers on the same scaled data.
    closed_form = LinearRegression(method="normal").fit(X_scaled, y)
    gradient_descent = LinearRegression(method="gd", lr=0.1, n_iter=300).fit(X_scaled, y)
    closed_loss = mean_squared_error(y, closed_form.predict(X_scaled))
    gd_loss = mean_squared_error(y, gradient_descent.predict(X_scaled))

    print("Closed-form coefficients:", np.round(closed_form.coef_, 4))
    print("Gradient-descent coefficients:", np.round(gradient_descent.coef_, 4))
    print("Maximum coefficient difference:",
          f"{np.max(np.abs(closed_form.coef_ - gradient_descent.coef_)):.3e}")
    print(f"Closed-form MSE: {closed_loss:.6f}")
    print(f"Gradient-descent MSE: {gd_loss:.6f}")

    # Show the effect of several stable learning rates on standardized features.
    learning_rates = [0.005, 0.02, 0.1, 0.25]
    fig, ax = plt.subplots(figsize=(8, 5))
    for lr in learning_rates:
        model = LinearRegression(method="gd", lr=lr, n_iter=300).fit(X_scaled, y)
        ax.plot(np.arange(len(model.loss_history_)), model.loss_history_,
                label=f"learning rate = {lr:g}")
    ax.axhline(closed_loss, color="black", linestyle="--", linewidth=1.5,
               label="closed-form minimum")
    ax.set(title="Gradient descent: effect of learning rate (scaled features)",
           xlabel="Iteration", ylabel="Mean squared error")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "gd_learning_rates.png", dpi=150)
    plt.close(fig)

    # Use a stable rate for each representation; scaling allows a much larger
    # learning rate and reaches the same least-squares minimum sooner.
    raw_model = LinearRegression(method="gd", lr=0.0004, n_iter=500).fit(X, y)
    scaled_model = LinearRegression(method="gd", lr=0.1, n_iter=500).fit(X_scaled, y)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(len(raw_model.loss_history_)), raw_model.loss_history_,
            label="unscaled features (learning rate = 0.0004)")
    ax.plot(np.arange(len(scaled_model.loss_history_)), scaled_model.loss_history_,
            label="standardized features (learning rate = 0.1)")
    ax.axhline(closed_loss, color="black", linestyle="--", linewidth=1.5,
               label="closed-form minimum")
    ax.set(title="Gradient descent: effect of feature scaling",
           xlabel="Iteration", ylabel="Mean squared error")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "gd_feature_scaling.png", dpi=150)
    plt.close(fig)

    print("Saved docs/gd_learning_rates.png")
    print("Saved docs/gd_feature_scaling.png")


if __name__ == "__main__":
    main()
