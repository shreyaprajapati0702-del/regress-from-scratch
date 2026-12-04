import numpy as np
import pytest
from regscratch import (LinearRegression, Ridge, Lasso, StandardScaler,
                        ElasticNet, cross_val_score)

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
    assert b.loss_history_[0] == pytest.approx(np.mean((y - y.mean()) ** 2))
    assert b.loss_history_[-1] < b.loss_history_[0]


def test_gd_converges_faster_with_scaled_features():
    rng = np.random.default_rng(7)
    X_mixed = rng.normal(size=(120, 3)) * np.array([0.1, 1.0, 10.0])
    y_mixed = X_mixed @ np.array([5.0, -2.0, 0.3]) + 3.0
    y_mixed += rng.normal(scale=0.2, size=120)
    X_scaled = StandardScaler().fit_transform(X_mixed)

    closed = LinearRegression().fit(X_scaled, y_mixed)
    scaled = LinearRegression("gd", lr=0.1, n_iter=300).fit(X_scaled, y_mixed)
    unscaled = LinearRegression("gd", lr=0.0004, n_iter=300).fit(X_mixed, y_mixed)

    assert np.allclose(scaled.coef_, closed.coef_, atol=1e-6)
    assert np.isclose(scaled.intercept_, closed.intercept_, atol=1e-6)
    assert scaled.loss_history_[-1] < unscaled.loss_history_[-1]


def test_newton_matches_closed_form_in_one_update():
    normal = LinearRegression(method="normal").fit(X, y)
    newton = LinearRegression(method="newton").fit(X, y)

    assert np.allclose(newton.coef_, normal.coef_, atol=1e-10)
    assert np.isclose(newton.intercept_, normal.intercept_, atol=1e-10)
    assert newton.n_iter_ == 1
    assert len(newton.loss_history_) == 2
    assert newton.loss_history_[1] < newton.loss_history_[0]


def test_newton_handles_rank_deficient_and_constant_features():
    X_singular = np.column_stack([X[:, 0], X[:, 0], np.full(len(X), 5.0)])
    normal = LinearRegression(method="normal").fit(X_singular, y)
    newton = LinearRegression(method="newton").fit(X_singular, y)

    assert np.all(np.isfinite(newton.coef_))
    assert np.allclose(newton.predict(X_singular), normal.predict(X_singular), atol=1e-8)


def test_sgd_converges_reproducibly_on_scaled_features():
    rng = np.random.default_rng(31)
    X_mixed = rng.normal(size=(180, 4)) * np.array([0.3, 1.0, 2.0, 4.0])
    y_mixed = X_mixed @ np.array([2.0, -1.0, 0.4, 0.7]) + 5.0
    y_mixed += rng.normal(scale=0.08, size=len(y_mixed))
    X_scaled = StandardScaler().fit_transform(X_mixed)
    normal = LinearRegression().fit(X_scaled, y_mixed)

    first = LinearRegression("sgd", lr=0.005, n_iter=300,
                              random_state=8).fit(X_scaled, y_mixed)
    second = LinearRegression("sgd", lr=0.005, n_iter=300,
                               random_state=8).fit(X_scaled, y_mixed)

    assert np.allclose(first.coef_, second.coef_)
    assert np.allclose(first.coef_, normal.coef_, atol=0.01)
    assert np.isclose(first.intercept_, normal.intercept_, atol=1e-10)
    assert first.loss_history_[-1] < first.loss_history_[0]
    assert first.n_iter_ == len(first.loss_history_) == 300


@pytest.mark.parametrize("lr,n_iter", [
    (0.0, 10), (-0.1, 10), (np.inf, 10), (0.01, 0), (0.01, 1.5),
])
def test_sgd_rejects_invalid_learning_rate_or_epoch_count(lr, n_iter):
    with pytest.raises(ValueError):
        LinearRegression("sgd", lr=lr, n_iter=n_iter).fit(X, y)


def test_ridge_shrinks_weights():
    small = np.linalg.norm(Ridge(alpha=0.0).fit(X, y).coef_)
    big = np.linalg.norm(Ridge(alpha=1000.0).fit(X, y).coef_)
    assert big < small


def test_lasso_produces_exact_zeros():
    m = Lasso(alpha=0.1).fit(X, y)
    assert m.coef_[2] == 0.0 and m.coef_[3] == 0.0


def test_elastic_net_lasso_limit():
    ours = ElasticNet(alpha=0.1, l1_ratio=1.0, n_iter=5000, tol=1e-12).fit(X, y)
    lasso = Lasso(alpha=0.1, n_iter=5000, tol=1e-12).fit(X, y)
    assert np.allclose(ours.coef_, lasso.coef_, atol=1e-12)
    assert np.isclose(ours.intercept_, lasso.intercept_)


def test_elastic_net_ridge_limit():
    alpha = 0.4
    ours = ElasticNet(alpha=alpha, l1_ratio=0.0, n_iter=5000, tol=1e-12).fit(X, y)
    # Ridge uses ||y-Xw||^2 + alpha_ridge*||w||^2, so alpha_ridge=n*alpha here.
    ridge = Ridge(alpha=len(y) * alpha).fit(X, y)
    assert np.allclose(ours.coef_, ridge.coef_, atol=1e-8)
    assert np.isclose(ours.intercept_, ridge.intercept_)


def test_elastic_net_combines_shrinkage_and_sparsity():
    model = ElasticNet(alpha=0.2, l1_ratio=0.8, n_iter=5000).fit(X, y)
    assert np.linalg.norm(model.coef_) < np.linalg.norm(LinearRegression().fit(X, y).coef_)
    assert model.coef_[2] == 0.0 and model.coef_[3] == 0.0
    assert np.isclose(model.intercept_, y.mean() - X.mean(axis=0) @ model.coef_)


def test_elastic_net_handles_zero_variance_features():
    X_constant = np.column_stack([X, np.full(len(X), 7.0)])
    model = ElasticNet(alpha=0.1, l1_ratio=0.5).fit(X_constant, y)
    assert model.coef_[-1] == 0.0
    assert np.isclose(model.intercept_, y.mean() - X_constant.mean(axis=0) @ model.coef_)


@pytest.mark.parametrize("kwargs", [
    {"alpha": -1}, {"alpha": np.inf}, {"alpha": np.nan},
    {"l1_ratio": -0.1}, {"l1_ratio": 1.1}, {"l1_ratio": np.nan},
    {"n_iter": 0}, {"n_iter": 1.5}, {"n_iter": True},
    {"tol": -1}, {"tol": np.inf},
])
def test_elastic_net_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        ElasticNet(**kwargs)


def test_elastic_net_converges_and_records_iterations():
    model = ElasticNet(alpha=0.1, l1_ratio=0.5, n_iter=5000, tol=1e-10).fit(X, y)
    assert 1 <= model.n_iter_ < model.n_iter
    assert np.all(np.isfinite(model.coef_))
    assert np.all(np.isfinite(model.predict(X)))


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
