"""Compare Newton's method and stochastic gradient descent for OLS.

Run from the project root with: python examples/optimization_methods.py
The example prints coefficient comparisons and saves a loss plot in docs/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from regscratch import LinearRegression, StandardScaler


OUT = Path(__file__).resolve().parent.parent / "docs"


def main():
    rng = np.random.default_rng(31)
    X = rng.normal(size=(180, 4)) * np.array([0.3, 1.0, 2.0, 4.0])
    y = X @ np.array([2.0, -1.0, 0.4, 0.7]) + 5.0
    y += rng.normal(scale=0.08, size=len(y))
    X_scaled = StandardScaler().fit_transform(X)

    closed_form = LinearRegression(method="normal").fit(X_scaled, y)
    newton = LinearRegression(method="newton").fit(X_scaled, y)
    sgd = LinearRegression(method="sgd", lr=0.005, n_iter=300,
                           random_state=8).fit(X_scaled, y)
    closed_loss = float(np.mean((y - closed_form.predict(X_scaled)) ** 2))

    print("Closed-form coefficients:", np.round(closed_form.coef_, 4))
    print("Newton coefficients:      ", np.round(newton.coef_, 4))
    print("SGD coefficients:         ", np.round(sgd.coef_, 4))
    print("Maximum Newton/closed-form difference:",
          f"{np.max(np.abs(newton.coef_ - closed_form.coef_)):.3e}")
    print(f"Final SGD MSE: {sgd.loss_history_[-1]:.6f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(len(newton.loss_history_)), newton.loss_history_,
            marker="o", label="Newton (one update)")
    ax.plot(np.arange(1, len(sgd.loss_history_) + 1), sgd.loss_history_,
            label="SGD (one shuffled pass per epoch)")
    ax.axhline(closed_loss, color="black", linestyle="--",
               label="closed-form minimum")
    ax.set(title="Newton's method and SGD for linear regression",
           xlabel="Update / epoch", ylabel="Mean squared error")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "newton_sgd_convergence.png", dpi=150)
    plt.close(fig)
    print("Saved docs/newton_sgd_convergence.png")


if __name__ == "__main__":
    main()
