"""Compare regression models for Spotify track popularity.

Run from the project root with: python examples/spotify_popularity.py
Only data/spotify/train.csv is read. The script creates a grouped validation
split and saves its plots in docs/.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from regscratch import ElasticNet, Lasso, LinearRegression, Ridge, StandardScaler
from regscratch.metrics import mae, r2, rmse


ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "spotify" / "train.csv"
DOCS_PATH = ROOT / "docs"

CONTINUOUS_FEATURES = (
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_ms",
)
INDICATOR_FEATURE = "explicit"
CATEGORICAL_FEATURES = ("key", "mode", "time_signature", "track_genre")
GROUP_COLUMN = "track_id"
TARGET_COLUMN = "popularity"
REQUIRED_COLUMNS = (
    GROUP_COLUMN, TARGET_COLUMN, *CONTINUOUS_FEATURES, INDICATOR_FEATURE,
    *CATEGORICAL_FEATURES,
)

# Fixed baseline settings, shared by the from-scratch and scikit-learn models.
RIDGE_ALPHA = 1000.0
L1_ALPHA = 0.05
ELASTIC_NET_ALPHA = 0.05
ELASTIC_NET_L1_RATIO = 0.5
COORDINATE_DESCENT_ITERATIONS = 1000
COORDINATE_DESCENT_TOLERANCE = 1e-4


def load_training_rows(path=TRAIN_PATH):
    """Load only the training target, group key, and approved predictors."""
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing_columns = set(REQUIRED_COLUMNS) - set(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(f"Training CSV is missing columns: {sorted(missing_columns)}")
        for row in reader:
            rows.append({column: row[column] for column in REQUIRED_COLUMNS})
    return rows


def group_train_validation_split(rows, validation_size=0.2, seed=42):
    """Return row indices with no track_id shared between the two partitions."""
    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1")
    if len(rows) < 2:
        raise ValueError("at least two rows are required")

    groups = np.asarray([str(row[GROUP_COLUMN]) for row in rows])
    unique_groups = np.unique(groups)
    if len(unique_groups) < 2:
        raise ValueError("at least two distinct track_id groups are required")
    shuffled_groups = np.random.default_rng(seed).permutation(unique_groups)
    n_validation_groups = min(
        len(unique_groups) - 1,
        max(1, int(round(len(unique_groups) * validation_size))),
    )
    validation_groups = set(shuffled_groups[:n_validation_groups])
    validation_mask = np.fromiter(
        (group in validation_groups for group in groups), dtype=bool, count=len(groups)
    )
    return np.flatnonzero(~validation_mask), np.flatnonzero(validation_mask)


def _category_value(feature, value):
    value = str(value).strip()
    if feature in {"key", "mode", "time_signature"}:
        return str(int(float(value)))
    return value


def _explicit_value(value):
    value = str(value).strip().lower()
    if value in {"true", "1"}:
        return 1.0
    if value in {"false", "0"}:
        return 0.0
    raise ValueError(f"explicit must be True/False or 1/0, got {value!r}")


class SpotifyPreprocessor:
    """Scale continuous columns and one-hot encode categories from fit rows."""

    def fit(self, rows):
        if not rows:
            raise ValueError("cannot fit preprocessing on an empty training set")
        continuous = np.asarray(
            [[float(row[name]) for name in CONTINUOUS_FEATURES] for row in rows],
            dtype=float,
        )
        self.scaler_ = StandardScaler().fit(continuous)
        self.categories_ = {
            feature: tuple(sorted({
                _category_value(feature, row[feature]) for row in rows
            }))
            for feature in CATEGORICAL_FEATURES
        }
        self.feature_names_ = list(CONTINUOUS_FEATURES) + [INDICATOR_FEATURE]
        for feature in CATEGORICAL_FEATURES:
            self.feature_names_.extend(
                f"{feature}={category}" for category in self.categories_[feature]
            )
        return self

    def transform(self, rows):
        if not hasattr(self, "scaler_"):
            raise RuntimeError("fit must be called before transform")
        if not rows:
            return np.empty((0, len(self.feature_names_)), dtype=float)

        continuous = np.asarray(
            [[float(row[name]) for name in CONTINUOUS_FEATURES] for row in rows],
            dtype=float,
        )
        blocks = [
            self.scaler_.transform(continuous),
            np.asarray([_explicit_value(row[INDICATOR_FEATURE]) for row in rows])[:, None],
        ]
        for feature in CATEGORICAL_FEATURES:
            categories = self.categories_[feature]
            category_index = {value: index for index, value in enumerate(categories)}
            encoded = np.zeros((len(rows), len(categories)), dtype=float)
            for row_index, row in enumerate(rows):
                value = _category_value(feature, row[feature])
                if value in category_index:
                    encoded[row_index, category_index[value]] = 1.0
            blocks.append(encoded)
        return np.column_stack(blocks)


def _model_pairs():
    from sklearn.linear_model import (
        ElasticNet as SklearnElasticNet,
        Lasso as SklearnLasso,
        LinearRegression as SklearnLinearRegression,
        Ridge as SklearnRidge,
    )

    return [
        ("LinearRegression", LinearRegression(method="normal"), SklearnLinearRegression()),
        ("Ridge", Ridge(alpha=RIDGE_ALPHA), SklearnRidge(alpha=RIDGE_ALPHA)),
        (
            "Lasso",
            Lasso(alpha=L1_ALPHA, n_iter=COORDINATE_DESCENT_ITERATIONS,
                  tol=COORDINATE_DESCENT_TOLERANCE),
            SklearnLasso(alpha=L1_ALPHA, max_iter=COORDINATE_DESCENT_ITERATIONS,
                         tol=COORDINATE_DESCENT_TOLERANCE),
        ),
        (
            "ElasticNet",
            ElasticNet(alpha=ELASTIC_NET_ALPHA, l1_ratio=ELASTIC_NET_L1_RATIO,
                       n_iter=COORDINATE_DESCENT_ITERATIONS,
                       tol=COORDINATE_DESCENT_TOLERANCE),
            SklearnElasticNet(alpha=ELASTIC_NET_ALPHA,
                              l1_ratio=ELASTIC_NET_L1_RATIO,
                              max_iter=COORDINATE_DESCENT_ITERATIONS,
                              tol=COORDINATE_DESCENT_TOLERANCE),
        ),
    ]


def compare_models(X_train, y_train, X_validation, y_validation):
    """Fit paired implementations on identical arrays and score validation."""
    results = []
    for family, scratch_model, sklearn_model in _model_pairs():
        for implementation, model in (
            ("From scratch", scratch_model),
            ("scikit-learn", sklearn_model),
        ):
            model.fit(X_train, y_train)
            predictions = np.asarray(model.predict(X_validation), dtype=float)
            results.append({
                "family": family,
                "implementation": implementation,
                "rmse": rmse(y_validation, predictions),
                "mae": mae(y_validation, predictions),
                "r2": r2(y_validation, predictions),
                "predictions": predictions,
                "estimator": model,
            })
    return results


def _print_comparison(results):
    print(f"{'Model':<20} {'Implementation':<15} {'RMSE':>10} {'MAE':>10} {'R²':>10}")
    print("-" * 69)
    for result in results:
        print(
            f"{result['family']:<20} {result['implementation']:<15} "
            f"{result['rmse']:>10.4f} {result['mae']:>10.4f} {result['r2']:>10.4f}"
        )


def save_plots(y_validation, results, output_dir=DOCS_PATH):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scratch_results = [r for r in results if r["implementation"] == "From scratch"]
    best = min(scratch_results, key=lambda result: result["rmse"])
    actual = np.asarray(y_validation, dtype=float)
    predicted = best["predictions"]
    low = min(float(actual.min()), float(predicted.min()))
    high = max(float(actual.max()), float(predicted.max()))

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(actual, predicted, alpha=0.28, s=13, edgecolors="none")
    ax.plot([low, high], [low, high], "k--", linewidth=1.5, label="perfect prediction")
    ax.set(title=f"Actual vs predicted popularity ({best['family']})",
           xlabel="Actual popularity", ylabel="Predicted popularity")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "spotify_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    families = ["LinearRegression", "Ridge", "Lasso", "ElasticNet"]
    x = np.arange(len(families))
    width = 0.36
    scratch_rmse = [next(r["rmse"] for r in results
                         if r["family"] == family and r["implementation"] == "From scratch")
                    for family in families]
    sklearn_rmse = [next(r["rmse"] for r in results
                         if r["family"] == family and r["implementation"] == "scikit-learn")
                    for family in families]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width / 2, scratch_rmse, width, label="From scratch")
    ax.bar(x + width / 2, sklearn_rmse, width, label="scikit-learn")
    ax.set(title="Validation RMSE by model and implementation",
           xlabel="Regression model", ylabel="RMSE", xticks=x)
    ax.set_xticklabels(families, rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "spotify_model_comparison.png", dpi=150)
    plt.close(fig)


def main():
    rows = load_training_rows()
    train_indices, validation_indices = group_train_validation_split(rows)
    train_rows = [rows[index] for index in train_indices]
    validation_rows = [rows[index] for index in validation_indices]

    preprocessor = SpotifyPreprocessor().fit(train_rows)
    X_train = preprocessor.transform(train_rows)
    X_validation = preprocessor.transform(validation_rows)
    y_train = np.asarray([float(row[TARGET_COLUMN]) for row in train_rows])
    y_validation = np.asarray([float(row[TARGET_COLUMN]) for row in validation_rows])

    train_groups = {row[GROUP_COLUMN] for row in train_rows}
    validation_groups = {row[GROUP_COLUMN] for row in validation_rows}
    if train_groups & validation_groups:
        raise RuntimeError("track_id leakage detected between training and validation")

    print(f"Training rows: {len(train_rows)}; validation rows: {len(validation_rows)}")
    print(f"Training groups: {len(train_groups)}; validation groups: {len(validation_groups)}")
    print(f"Preprocessed feature columns: {X_train.shape[1]}")
    results = compare_models(X_train, y_train, X_validation, y_validation)
    _print_comparison(results)
    save_plots(y_validation, results)
    print("Saved docs/spotify_actual_vs_predicted.png")
    print("Saved docs/spotify_model_comparison.png")


if __name__ == "__main__":
    main()
