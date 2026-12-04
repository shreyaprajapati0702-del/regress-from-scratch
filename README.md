# regscratch

Linear, ridge, lasso and elastic net regression implemented **from scratch with NumPy only**
(no scikit-learn in the library itself). scikit-learn is used only in the test
suite, to verify that the from-scratch models produce the same coefficients.

## What's inside

| Module | Contents |
|---|---|
| `models.py` | `LinearRegression` (normal equation + gradient descent), `Ridge` (closed form), `Lasso` and `ElasticNet` (coordinate descent with soft-thresholding) |
| `features.py` | `StandardScaler`, `polynomial_features`, `gaussian_basis` |
| `metrics.py` | MSE, RMSE, MAE, R² |
| `model_selection.py` | `train_test_split`, k-fold CV, `cross_val_score` |

## Install and test

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
python examples/demo.py      # regenerates the figures in docs/
python examples/convergence.py  # compares closed-form and gradient-descent OLS
python examples/spotify_popularity.py  # compares popularity regressors
```

The convergence experiment prints the solver comparison and saves plots of
loss versus iteration for several learning rates and for scaled versus
unscaled features in `docs/`.

## Spotify popularity experiment

Download the CSV files from Kaggle's [predict Spotify track popularity
competition](https://www.kaggle.com/competitions/predict-spotify-track-popularity/data)
and place them in `data/spotify/` as `train.csv`, `test.csv`, and
`sample_submission.csv`. Install the development dependencies with
`pip install -e ".[dev]"`, then run:

```bash
python examples/spotify_popularity.py
```

The example uses only `train.csv`: it creates a `track_id`-grouped validation
split, fits preprocessing on training rows, and compares the from-scratch
regressors with scikit-learn equivalents. It prints validation RMSE, MAE, and
R² and writes `docs/spotify_actual_vs_predicted.png` and
`docs/spotify_model_comparison.png`. `test.csv` and the placeholder values in
`sample_submission.csv` are not used. The raw `data/` directory and
`.DS_Store` files are ignored by Git.

The from-scratch and scikit-learn models use equivalent objectives and the
same regularisation settings. The coordinate-descent `tol` values do not have
identical stopping rules: our Lasso and ElasticNet stop based on coefficient
changes, while scikit-learn uses a duality-gap criterion. They can therefore
stop at different iterations and produce small numerical differences.

## Quick example

```python
from regscratch import Ridge, StandardScaler, polynomial_features, cross_val_score

F = StandardScaler().fit_transform(polynomial_features(x, 12))
print(cross_val_score(Ridge(alpha=0.5), F, y, k=5).mean())   # 5-fold CV RMSE
```

Elastic Net combines L1 feature selection with L2 shrinkage. Fit it with the
same `fit` and `predict` interface as the other regressors:

```python
from regscratch import ElasticNet

model = ElasticNet(alpha=0.1, l1_ratio=0.5).fit(X_train, y_train)
predictions = model.predict(X_test)
```

`l1_ratio=1` gives the Lasso penalty; `l1_ratio=0` gives the L2 penalty.

## Results

![Overfitting vs regularisation](docs/overfitting.png)
![Gaussian basis functions](docs/basis_functions.png)
![Ridge vs Lasso coefficient paths](docs/coef_paths.png)

Ridge shrinks all coefficients smoothly toward zero; Lasso drives
irrelevant ones to *exactly* zero (feature selection).

## The maths

- OLS: minimise ‖y − Xw‖². Solved via least squares (avoids explicitly inverting XᵀX).
- Ridge: minimise ‖y − Xw‖² + α‖w‖², giving w = (XᵀX + αI)⁻¹Xᵀy.
- Lasso: minimise (1/2n)‖y − Xw‖² + α‖w‖₁. No closed form because |w| is not
  differentiable at 0, so each coordinate is updated with a soft-threshold.
- Elastic Net minimises:

  $$
  \frac{1}{2n}\lVert y-Xw\rVert_2^2
  + \alpha r\lVert w\rVert_1
  + \frac{\alpha(1-r)}{2}\lVert w\rVert_2^2,
  $$

  where `r` is `l1_ratio`. It uses coordinate descent with soft-thresholding
  for the L1 term and a modified denominator for the L2 term.
- The intercept is handled by centring X and y, so it is never penalised.

## License
MIT
