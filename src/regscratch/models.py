import numpy as np


class _LinearModel:
    """Shared logic. The intercept is handled by centering X and y, so it is
    never penalised by the regularised models."""

    def _center(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float).ravel()
        self._x_mean = X.mean(axis=0)
        self._y_mean = y.mean()
        return X - self._x_mean, y - self._y_mean

    def _finish(self, w):
        self.coef_ = w
        self.intercept_ = float(self._y_mean - self._x_mean @ w)
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.coef_ + self.intercept_

    def score(self, X, y):
        """R^2 on (X, y)."""
        y = np.asarray(y, float).ravel()
        resid = y - self.predict(X)
        return float(1 - resid @ resid / np.sum((y - y.mean()) ** 2))


class LinearRegression(_LinearModel):
    """Ordinary least squares.

    method="normal": solves min ||y - Xw||^2 via least squares (stable
                     alternative to inverting X^T X).
    method="gd":     batch gradient descent; loss_history_ shows convergence.
    """

    def __init__(self, method="normal", lr=0.01, n_iter=1000):
        self.method, self.lr, self.n_iter = method, lr, n_iter

    def fit(self, X, y):
        Xc, yc = self._center(X, y)
        if self.method == "normal":
            w, *_ = np.linalg.lstsq(Xc, yc, rcond=None)
        elif self.method == "gd":
            n = len(yc)
            w = np.zeros(Xc.shape[1])
            self.loss_history_ = []
            for _ in range(self.n_iter):
                resid = Xc @ w - yc
                self.loss_history_.append(float(resid @ resid / n))
                w -= self.lr * (2.0 / n) * (Xc.T @ resid)
        else:
            raise ValueError("method must be 'normal' or 'gd'")
        return self._finish(w)


class Ridge(_LinearModel):
    """L2-regularised least squares: min ||y - Xw||^2 + alpha ||w||^2.
    Closed form: w = (X^T X + alpha I)^-1 X^T y."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        Xc, yc = self._center(X, y)
        d = Xc.shape[1]
        w = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(d), Xc.T @ yc)
        return self._finish(w)


def _soft_threshold(rho, lam):
    return np.sign(rho) * max(abs(rho) - lam, 0.0)


class Lasso(_LinearModel):
    """L1-regularised least squares via cyclic coordinate descent:
    min (1/2n) ||y - Xw||^2 + alpha ||w||_1.
    No closed form exists because |w| is not differentiable at 0."""

    def __init__(self, alpha=1.0, n_iter=1000, tol=1e-8):
        self.alpha, self.n_iter, self.tol = alpha, n_iter, tol

    def fit(self, X, y):
        Xc, yc = self._center(X, y)
        n, d = Xc.shape
        w = np.zeros(d)
        col_sq = (Xc ** 2).sum(axis=0) / n
        resid = yc.copy()
        for it in range(self.n_iter):
            max_change = 0.0
            for j in range(d):
                if col_sq[j] == 0:
                    continue
                old = w[j]
                rho = Xc[:, j] @ resid / n + col_sq[j] * old
                w[j] = _soft_threshold(rho, self.alpha) / col_sq[j]
                if w[j] != old:
                    resid -= Xc[:, j] * (w[j] - old)
                    max_change = max(max_change, abs(w[j] - old))
            if max_change < self.tol:
                break
        self.n_iter_ = it + 1
        return self._finish(w)
