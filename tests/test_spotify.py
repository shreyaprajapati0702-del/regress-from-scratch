import numpy as np

from examples.spotify_popularity import (
    CATEGORICAL_FEATURES,
    CONTINUOUS_FEATURES,
    INDICATOR_FEATURE,
    SpotifyPreprocessor,
    compare_models,
    group_train_validation_split,
)


def _row(group, offset=0.0, explicit="False", key="0", mode="1",
         time_signature="4", genre="pop"):
    row = {"track_id": group, "explicit": explicit, "key": key,
           "mode": mode, "time_signature": time_signature,
           "track_genre": genre, "popularity": str(30 + offset)}
    for index, feature in enumerate(CONTINUOUS_FEATURES):
        row[feature] = str(offset + index + 1.0)
    return row


def test_spotify_preprocessor_scales_and_encodes_with_training_columns():
    training = [
        _row("a", 0.0, explicit="False", key="0", genre="pop"),
        _row("b", 2.0, explicit="True", key="4", genre="rock"),
    ]
    validation = [_row("c", 20.0, explicit="False", key="11", genre="unseen")]
    preprocessor = SpotifyPreprocessor().fit(training)
    X_train = preprocessor.transform(training)
    X_validation = preprocessor.transform(validation)

    assert X_train.shape[1] == X_validation.shape[1] == len(preprocessor.feature_names_)
    training_continuous = np.asarray(
        [[float(row[name]) for name in CONTINUOUS_FEATURES] for row in training]
    )
    validation_continuous = np.asarray(
        [[float(row[name]) for name in CONTINUOUS_FEATURES] for row in validation]
    )
    expected_mean = training_continuous.mean(axis=0)
    expected_scale = training_continuous.std(axis=0)
    assert np.allclose(preprocessor.scaler_.mean_, expected_mean)
    assert np.allclose(preprocessor.scaler_.scale_, expected_scale)
    assert np.allclose(
        X_validation[0, :len(CONTINUOUS_FEATURES)],
        (validation_continuous[0] - expected_mean) / expected_scale,
    )
    assert np.allclose(X_train[:, :len(CONTINUOUS_FEATURES)].mean(axis=0), 0.0)
    assert np.allclose(X_train[:, :len(CONTINUOUS_FEATURES)].std(axis=0), 1.0)
    assert preprocessor.feature_names_[len(CONTINUOUS_FEATURES)] == INDICATOR_FEATURE
    explicit_index = preprocessor.feature_names_.index(INDICATOR_FEATURE)
    assert np.array_equal(X_train[:, explicit_index], [0.0, 1.0])
    assert "key=11" not in preprocessor.feature_names_
    assert "track_genre=unseen" not in preprocessor.feature_names_
    for feature in ("key", "track_genre"):
        encoded_columns = [i for i, name in enumerate(preprocessor.feature_names_)
                           if name.startswith(f"{feature}=")]
        assert np.all(X_validation[0, encoded_columns] == 0.0)
    for feature in ("mode", "time_signature"):
        encoded_columns = [i for i, name in enumerate(preprocessor.feature_names_)
                           if name.startswith(f"{feature}=")]
        assert X_validation[0, encoded_columns].sum() == 1.0


def test_group_split_keeps_repeated_track_ids_together():
    rows = [
        {"track_id": track_id}
        for track_id in ("a", "a", "b", "c", "c", "d", "e", "e", "f", "g")
    ]
    train_indices, validation_indices = group_train_validation_split(
        rows, validation_size=0.3, seed=13
    )
    train_groups = {rows[index]["track_id"] for index in train_indices}
    validation_groups = {rows[index]["track_id"] for index in validation_indices}

    assert train_groups.isdisjoint(validation_groups)
    assert sorted(np.concatenate([train_indices, validation_indices])) == list(range(len(rows)))
    assert np.array_equal(
        validation_indices,
        group_train_validation_split(rows, validation_size=0.3, seed=13)[1],
    )


def test_model_comparison_reports_both_implementations_and_metrics():
    rng = np.random.default_rng(17)
    X = rng.normal(size=(100, 5))
    y = X @ np.array([2.0, -1.5, 0.0, 0.7, 0.0]) + 8.0
    y += rng.normal(scale=0.1, size=len(y))
    results = compare_models(X[:75], y[:75], X[75:], y[75:])

    assert len(results) == 8
    assert {result["family"] for result in results} == {
        "LinearRegression", "Ridge", "Lasso", "ElasticNet"
    }
    assert {result["implementation"] for result in results} == {
        "From scratch", "scikit-learn"
    }
    for result in results:
        assert np.isfinite(result["rmse"])
        assert np.isfinite(result["mae"])
        assert np.isfinite(result["r2"])
        assert result["predictions"].shape == y[75:].shape

    for family in ("LinearRegression", "Ridge", "Lasso", "ElasticNet"):
        pair = [result for result in results if result["family"] == family]
        assert np.isclose(pair[0]["rmse"], pair[1]["rmse"], atol=1e-3)
