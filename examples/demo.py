"""Generates the three figures used in the README. Run: python examples/demo.py"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from regscratch import (LinearRegression, Ridge, Lasso, StandardScaler,
                        polynomial_features, gaussian_basis, train_test_split,
                        cross_val_score, rmse)

OUT = os.path.join(os.path.dirname(__file__), "..", "docs")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)

# ---------- 1. Overfitting with polynomial features, tamed by ridge ----------
x = np.sort(rng.uniform(-3, 3, 30))
y = np.sin(x) + rng.normal(scale=0.3, size=30)
grid = np.linspace(-3, 3, 300)
deg = 12
sc = StandardScaler().fit(polynomial_features(x, deg))
F, G = sc.transform(polynomial_features(x, deg)), sc.transform(polynomial_features(grid, deg))

plt.figure(figsize=(7, 4.5))
plt.scatter(x, y, c="k", s=18, label="data")
plt.plot(grid, np.sin(grid), "g--", label="true function")
plt.plot(grid, LinearRegression().fit(F, y).predict(G), label="OLS, degree 12 (overfits)")
plt.plot(grid, Ridge(alpha=0.5).fit(F, y).predict(G), label="Ridge, alpha=0.5")
plt.ylim(-2, 2); plt.legend(); plt.title("Overfitting vs regularisation")
plt.tight_layout(); plt.savefig(f"{OUT}/overfitting.png", dpi=130); plt.close()

# ---------- 2. Gaussian basis functions ----------
centers = np.linspace(-3, 3, 9)
B, BG = gaussian_basis(x, centers, 0.7), gaussian_basis(grid, centers, 0.7)
plt.figure(figsize=(7, 4.5))
plt.scatter(x, y, c="k", s=18)
plt.plot(grid, LinearRegression().fit(B, y).predict(BG), label="Gaussian basis fit")
plt.plot(grid, np.sin(grid), "g--", label="true function")
plt.legend(); plt.title("Linear regression on Gaussian basis functions")
plt.tight_layout(); plt.savefig(f"{OUT}/basis_functions.png", dpi=130); plt.close()

# ---------- 3. Ridge vs Lasso coefficient paths + CV choice of alpha ----------
X = rng.normal(size=(150, 8))
true_w = np.array([4, -3, 2, 0, 0, 0, 0, 0.0])
yy = X @ true_w + rng.normal(scale=1.0, size=150)
alphas = np.logspace(-3, 1, 30)
ridge_path = np.array([Ridge(a * 150).fit(X, yy).coef_ for a in alphas])
lasso_path = np.array([Lasso(a).fit(X, yy).coef_ for a in alphas])

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a_, path, name in [(ax[0], ridge_path, "Ridge"), (ax[1], lasso_path, "Lasso")]:
    a_.plot(alphas, path); a_.set_xscale("log")
    a_.set_title(f"{name} coefficient path"); a_.set_xlabel("alpha")
ax[0].set_ylabel("coefficient value")
plt.tight_layout(); plt.savefig(f"{OUT}/coef_paths.png", dpi=130); plt.close()

cv = [cross_val_score(Lasso(a), X, yy, k=5).mean() for a in alphas]
best = alphas[int(np.argmin(cv))]
Xtr, Xte, ytr, yte = train_test_split(X, yy, 0.25, seed=1)
final = Lasso(best).fit(Xtr, ytr)
print(f"Best Lasso alpha by 5-fold CV: {best:.4f}")
print(f"Test RMSE: {rmse(yte, final.predict(Xte)):.3f}")
print("Recovered coefficients:", np.round(final.coef_, 2))
