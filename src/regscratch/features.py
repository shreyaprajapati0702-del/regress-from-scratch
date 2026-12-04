import numpy as np


class StandardScaler:
    """Zero-mean, unit-variance scaling. Fit on training data only."""

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std == 0, 1.0, std)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean_) / self.scale_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


def polynomial_features(x, degree):
    """1-D input -> columns [x, x^2, ..., x^degree] (no bias column)."""
    x = np.asarray(x, float).reshape(-1, 1)
    return np.hstack([x ** d for d in range(1, degree + 1)])


def gaussian_basis(x, centers, width):
    """1-D input -> Gaussian (RBF) basis functions, one column per center."""
    x = np.asarray(x, float).reshape(-1, 1)
    centers = np.asarray(centers, float).reshape(1, -1)
    return np.exp(-((x - centers) ** 2) / (2 * width ** 2))
