import numpy as np

from examples.bias_variance import repeated_split_errors


def test_repeated_split_bias_variance_errors_have_expected_shape():
    degrees, train_errors, validation_errors = repeated_split_errors(
        n_repeats=3, max_degree=4, sample_count=40, seed=9
    )

    assert np.array_equal(degrees, [1, 2, 3, 4])
    assert train_errors.shape == validation_errors.shape == (3, 4)
    assert np.all(np.isfinite(train_errors))
    assert np.all(np.isfinite(validation_errors))
