# Can Math Predict a Banger? 🎧

[![CI](https://github.com/OWNER/REPOSITORY/actions/workflows/tests.yml/badge.svg)](https://github.com/OWNER/REPOSITORY/actions/workflows/tests.yml)

**A from-scratch machine learning project exploring whether a song's audio features can predict its Spotify popularity.**

Can we get an idea of how popular a song might become just by looking at its audio features?

Things like danceability, energy, tempo, and acousticness describe the way a song sounds. In this project, I explore whether these features can help predict a song's popularity on Spotify.

To do this, I built **`regscratch`**, a small regression library using NumPy, implementing algorithms such as Linear Regression, Ridge, Lasso, and Elastic Net from scratch. I then used these models in a Spotify popularity prediction experiment and compared their results with scikit-learn.

The goal was not just to train a model, but to understand how these algorithms work, implement them myself, and see how well they perform on a real dataset.

---

## The Spotify experiment: Can we predict popularity?

### Dataset and approach

The experiment uses the [Spotify Track Popularity dataset on Kaggle](https://www.kaggle.com/competitions/predict-spotify-track-popularity/data).

The dataset contains information about songs, including:

- **Audio features:** danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, and tempo.
- **Other features:** duration, explicit-content status, musical key, mode, time signature, and genre.
- **Target:** Spotify popularity score.

I deliberately left out the track name, artist, album, and Spotify ID. The idea was to see how much we could learn from the song's characteristics alone.

### How the experiment works

1. The labelled training data is divided into training and validation sets. A group-aware split keeps repeated tracks together, avoiding overlap between the two sets.
2. Numerical features are scaled using statistics calculated from the training data only.
3. Categorical features such as genre, key, and time signature are one-hot encoded.
4. The same processed data and validation split are used for all model comparisons.
5. Each from-scratch implementation is compared with its scikit-learn counterpart using RMSE, MAE, and R².

The experiment does not use the competition's unlabeled test data or the placeholder values in its sample submission file.

### Results

The following results are from the held-out validation set. Each pair is reported as **from scratch / scikit-learn**.

| Model             | RMSE              | MAE               | R²              |
| ----------------- | ----------------- | ----------------- | --------------- |
| Linear Regression | 19.2978 / 19.2978 | 14.1536 / 14.1536 | 0.2582 / 0.2582 |
| Ridge             | 20.4414 / 20.4414 | 16.5097 / 16.5097 | 0.1676 / 0.1676 |
| Lasso             | 19.9201 / 19.9201 | 15.7966 / 15.7966 | 0.2096 / 0.2096 |
| Elastic Net       | 21.1718 / 21.1718 | 17.4821 / 17.4821 | 0.1071 / 0.1071 |

The results show that the implementations produce matching validation metrics at the displayed precision. This provides a useful check against the scikit-learn implementations.

The R² values also show that audio features alone explain only part of the variation in Spotify popularity. Other factors, which this experiment does not model, may matter too.

### Actual vs. predicted popularity

![Actual vs. predicted Spotify popularity](docs/spotify_actual_vs_predicted.png)

### Comparing the models

![Validation RMSE comparison across models](docs/spotify_model_comparison.png)

---

## Building regression from scratch

The Spotify experiment is built on `regscratch`, a NumPy-based library containing regression algorithms and supporting utilities.

### Models implemented

| Model             | What it does                                                                |
| ----------------- | --------------------------------------------------------------------------- |
| Linear Regression | Finds a linear relationship between input features and the target.          |
| Ridge Regression  | Uses L2 regularisation to shrink coefficients and reduce overfitting.       |
| Lasso Regression  | Uses L1 regularisation, which can reduce some coefficients to exactly zero. |
| Elastic Net       | Combines L1 and L2 regularisation.                                          |

### Other features

Alongside the regression models, the project includes:

- **Feature engineering:** Standard scaling, polynomial features, and Gaussian basis functions.
- **Evaluation metrics:** Mean Squared Error, Root Mean Squared Error, Mean Absolute Error, and R².
- **Model selection:** Train/test splitting, k-fold indices, and cross-validation.
- **Optimisation:** Normal equation, Gradient Descent, Newton's method, and Stochastic Gradient Descent.

![Polynomial overfitting and Ridge regularization](docs/overfitting.png)

![Gaussian basis function fit](docs/basis_functions.png)

![Ridge and Lasso coefficient paths](docs/coef_paths.png)

---

## Optimisation methods

I also implemented different ways of finding the coefficients for ordinary least squares regression.

| Method                      | How it works                                                       |
| --------------------------- | ------------------------------------------------------------------ |
| Normal Equation             | Uses `numpy.linalg.lstsq` to find the least-squares solution.      |
| Gradient Descent            | Updates the coefficients using the gradient over the full dataset. |
| Newton's Method             | Uses the gradient and Hessian to move towards the minimum.         |
| Stochastic Gradient Descent | Updates the coefficients one training example at a time.           |

For the OLS objective, Newton's method reaches the least-squares solution in one update, since the objective is quadratic. The implementation also handles rank-deficient designs using a least-squares Hessian solve.

SGD shuffles the training examples and updates the coefficients one example at a time. Its behaviour can depend on the learning rate, number of epochs, and feature scaling.

Run the example to compare Newton's method and SGD:

```bash
python examples/optimization_methods.py
```

The example generates a convergence plot showing their loss histories.

![Gradient descent loss for multiple learning rates](docs/gd_learning_rates.png)

![Gradient descent on scaled and unscaled features](docs/gd_feature_scaling.png)

![Newton and SGD loss convergence](docs/newton_sgd_convergence.png)

---

## Understanding bias and variance

A model that is too simple may fail to capture patterns in the data. A model that is too complex may fit the training data very well but perform poorly on unseen examples.

To explore this trade-off, I implemented a bias–variance experiment using polynomial regression.

The experiment:

- Fits polynomial models of different degrees.
- Repeats the experiment over 30 seeded train/validation splits.
- Fits feature scaling separately on each training split.
- Compares average training and validation MSE, along with the variation across splits.

This helps illustrate how increasing model complexity can improve training performance while eventually making validation performance worse.

![Bias and variance across polynomial degrees](docs/bias_variance.png)

---

## A little more of the maths

Let $X$ be the feature matrix, $y$ the target, $w$ the coefficient vector, and $b$ the intercept.

**Ordinary Least Squares**

$$
\min_{w,b} \; \frac{1}{n}\sum_{i=1}^{n}\left(y_i - x_i^{\mathsf T}w - b\right)^2
$$

**Ridge Regression**

Adds a penalty on the squared magnitude of the coefficients:

$$
\min_w \; \lVert y_c - X_c w \rVert_2^2 + \alpha \lVert w \rVert_2^2
$$

**Lasso Regression**

Uses an L1 penalty, encouraging some coefficients to become zero:

$$
\min_w \; \frac{1}{2n}\lVert y_c - X_c w \rVert_2^2
+ \alpha \lVert w \rVert_1
$$

**Elastic Net**

Combines both penalties:

$$
\min_w \; \frac{1}{2n}\lVert y_c - X_c w \rVert_2^2
+ \alpha r \lVert w \rVert_1
+ \frac{\alpha(1-r)}{2} \lVert w \rVert_2^2
$$

Here, $r$ is the `l1_ratio` parameter. The intercept is handled separately by centring the features and target, so it is not penalised.

---

## Project structure

```text
regress-from-scratch/
├── .github/
│   └── workflows/
│       └── tests.yml
├── data/
│   └── spotify/              # Local dataset (not tracked by Git)
├── docs/                     # Generated plots
├── examples/
│   ├── demo.py
│   ├── convergence.py
│   ├── spotify_popularity.py
│   ├── bias_variance.py
│   └── optimization_methods.py
├── src/
│   └── regscratch/
│       ├── models.py
│       ├── features.py
│       ├── metrics.py
│       └── model_selection.py
├── tests/
├── pyproject.toml
├── README.md
└── LICENSE
```

## Getting started

### Installation

Clone the repository and move into the project directory:

```bash
git clone <your-repository-url>
cd regress-from-scratch
```

Create a virtual environment and install the project:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

### Run the examples

```bash
python examples/demo.py
python examples/convergence.py
python examples/spotify_popularity.py
python examples/bias_variance.py
python examples/optimization_methods.py
```

To run the Spotify experiment, first download the CSV files from Kaggle and place them in `data/spotify/` as `train.csv`, `test.csv`, and `sample_submission.csv`.

### Quick example

Here is a small example of fitting an Elastic Net model:

```python
import numpy as np
from regscratch import ElasticNet, StandardScaler, rmse

rng = np.random.default_rng(4)
X = rng.normal(size=(160, 4))
y = X @ np.array([2.5, -1.0, 0.0, 0.8]) + 3.0
y += rng.normal(scale=0.2, size=len(y))

scaler = StandardScaler().fit(X)
X_scaled = scaler.transform(X)

model = ElasticNet(alpha=0.05, l1_ratio=0.5)
model.fit(X_scaled, y)

predictions = model.predict(X_scaled)
print(f"RMSE: {rmse(y, predictions):.3f}")
```

---

## Tests and continuous integration

The project includes tests for the regression models, feature transformations, metrics, optimisation methods, and experiments.

Run the test suite locally:

```bash
python -m pytest
```

GitHub Actions is configured to run the tests automatically on pushes and pull requests targeting `main`, using Python 3.10, 3.11, and 3.12.

The CI badge at the top will be connected once the repository is uploaded to GitHub and its URL is known.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

---

**Built with Python and NumPy.**
