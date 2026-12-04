import copy
import numpy as np
from .metrics import rmse


def train_test_split(X, y, test_size=0.2, seed=0):
    X, y = np.asarray(X), np.asarray(y)
    idx = np.random.default_rng(seed).permutation(len(y))
    n_test = int(round(len(y) * test_size))
    test, train = idx[:n_test], idx[n_test:]
    return X[train], X[test], y[train], y[test]


def kfold_indices(n, k=5, seed=0):
    """Yield (train_idx, val_idx) for k folds."""
    idx = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(idx, k)
    for i in range(k):
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, folds[i]


def cross_val_score(model, X, y, k=5, metric=rmse, seed=0):
    """Return the metric on each validation fold (a fresh copy of the model
    is fitted per fold)."""
    X, y = np.asarray(X), np.asarray(y)
    scores = []
    for tr, va in kfold_indices(len(y), k, seed):
        m = copy.deepcopy(model).fit(X[tr], y[tr])
        scores.append(metric(y[va], m.predict(X[va])))
    return np.array(scores)
