import numpy as np
import pytest
from regscratch import (LinearRegression, Ridge, Lasso, StandardScaler,
                        cross_val_score)

rng = np.random.default_rng(42)
X = rng.normal(size=(200, 5))
true_w = np.array([3.0, -2.0, 0.0, 0.0, 1.5])
y = X @ true_w + 4.0 + rng.normal(scale=0.1, size=200)


def test_ols_recovers_weights():
    m = LinearRegression().fit(X, y)
    assert np.allclose(m.coef_, true_w, atol=0.05)
    assert abs(m.intercept_ - 4.0) < 0.05


def test_gd_matches_normal_equation():
    a = LinearRegression("normal").fit(X, y)
    b = LinearRegression("gd", lr=0.05, n_iter=2000).fit(X, y)
    assert np.allclose(a.coef_, b.coef_, atol=1e-3)
    assert b.loss_history_[-1] < b.loss_history_[0]


def test_ridge_shrinks_weights():
    small = np.linalg.norm(Ridge(alpha=0.0).fit(X, y).coef_)
    big = np.linalg.norm(Ridge(alpha=1000.0).fit(X, y).coef_)
    assert big < small


def test_lasso_produces_exact_zeros():
    m = Lasso(alpha=0.1).fit(X, y)
    assert m.coef_[2] == 0.0 and m.coef_[3] == 0.0


def test_cross_val_returns_k_scores():
    assert len(cross_val_score(Ridge(1.0), X, y, k=5)) == 5


def test_scaler():
    Z = StandardScaler().fit_transform(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-9)
    assert np.allclose(Z.std(axis=0), 1, atol=1e-9)


# ---- Validation against scikit-learn (skipped if not installed) ----
sk = pytest.importorskip("sklearn.linear_model")


def test_ridge_matches_sklearn():
    ours = Ridge(alpha=2.5).fit(X, y)
    ref = sk.Ridge(alpha=2.5).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_, atol=1e-8)
    assert np.isclose(ours.intercept_, ref.intercept_)


def test_lasso_matches_sklearn():
    ours = Lasso(alpha=0.1, n_iter=5000, tol=1e-12).fit(X, y)
    ref = sk.Lasso(alpha=0.1, tol=1e-12, max_iter=100000).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_, atol=1e-5)
