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
    method="newton": one Hessian-based Newton update; the quadratic objective
                     reaches its least-squares solution in one step.
    method="sgd":    stochastic gradient descent; n_iter counts epochs and
                     loss_history_ stores the full-data loss after each epoch.
    """

    def __init__(self, method="normal", lr=0.01, n_iter=1000, random_state=0):
        self.method, self.lr, self.n_iter = method, lr, n_iter
        self.random_state = random_state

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
        elif self.method == "newton":
            n = len(yc)
            w = np.zeros(Xc.shape[1])
            self.loss_history_ = [float(np.mean(yc ** 2))]
            gradient = (2.0 / n) * (Xc.T @ (Xc @ w - yc))
            hessian = (2.0 / n) * (Xc.T @ Xc)
            # Least squares on the Hessian also handles rank-deficient features.
            step, *_ = np.linalg.lstsq(hessian, gradient, rcond=None)
            w -= step
            self.loss_history_.append(float(np.mean((Xc @ w - yc) ** 2)))
            self.n_iter_ = 1
        elif self.method == "sgd":
            try:
                lr = float(self.lr)
            except (TypeError, ValueError) as exc:
                raise ValueError("lr must be a finite positive number for SGD") from exc
            if not np.isfinite(lr) or lr <= 0:
                raise ValueError("lr must be a finite positive number for SGD")
            if (isinstance(self.n_iter, (bool, np.bool_))
                    or not isinstance(self.n_iter, (int, np.integer))
                    or self.n_iter < 1):
                raise ValueError("n_iter must be a positive integer for SGD")

            n = len(yc)
            w = np.zeros(Xc.shape[1])
            rng = np.random.default_rng(self.random_state)
            self.loss_history_ = []
            for epoch in range(self.n_iter):
                for i in rng.permutation(n):
                    error = Xc[i] @ w - yc[i]
                    w -= lr * 2.0 * Xc[i] * error
                resid = Xc @ w - yc
                self.loss_history_.append(float(resid @ resid / n))
            self.n_iter_ = epoch + 1
        else:
            raise ValueError("method must be 'normal', 'gd', 'newton', or 'sgd'")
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


class ElasticNet(_LinearModel):
    """Elastic Net via cyclic coordinate descent.

    Minimises (1/2n) ||y - Xw||^2 + alpha*l1_ratio*||w||_1
    + (alpha*(1-l1_ratio)/2) ||w||^2. The intercept is not penalised.
    """

    def __init__(self, alpha=1.0, l1_ratio=0.5, n_iter=1000, tol=1e-8):
        try:
            alpha, l1_ratio, tol = float(alpha), float(l1_ratio), float(tol)
        except (TypeError, ValueError) as exc:
            raise ValueError("alpha, l1_ratio, and tol must be finite numbers") from exc
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and non-negative")
        if not np.isfinite(l1_ratio) or not 0 <= l1_ratio <= 1:
            raise ValueError("l1_ratio must be finite and between 0 and 1")
        if isinstance(n_iter, (bool, np.bool_)) or not isinstance(n_iter, (int, np.integer)) or n_iter < 1:
            raise ValueError("n_iter must be a positive integer")
        if not np.isfinite(tol) or tol < 0:
            raise ValueError("tol must be finite and non-negative")
        self.alpha, self.l1_ratio = alpha, l1_ratio
        self.n_iter, self.tol = int(n_iter), tol

    def fit(self, X, y):
        Xc, yc = self._center(X, y)
        n, d = Xc.shape
        w = np.zeros(d)
        col_sq = (Xc ** 2).sum(axis=0) / n
        resid = yc.copy()
        l1_penalty = self.alpha * self.l1_ratio
        l2_penalty = self.alpha * (1.0 - self.l1_ratio)

        for it in range(self.n_iter):
            max_change = 0.0
            for j in range(d):
                if col_sq[j] == 0:
                    continue
                old = w[j]
                rho = Xc[:, j] @ resid / n + col_sq[j] * old
                w[j] = _soft_threshold(rho, l1_penalty) / (col_sq[j] + l2_penalty)
                if w[j] != old:
                    resid -= Xc[:, j] * (w[j] - old)
                    max_change = max(max_change, abs(w[j] - old))
            if max_change < self.tol:
                break

        self.n_iter_ = it + 1
        return self._finish(w)
