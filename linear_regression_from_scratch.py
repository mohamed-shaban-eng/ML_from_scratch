"""Linear regression and L2-regularized linear regression from scratch.

Both example datasets are generated inside this file, so no external CSV/TXT
files or data folder are required.
"""

import matplotlib.pyplot as plt
import numpy as np


POLYNOMIAL_DEGREE = 6


# -----------------------------------------------------------------------------
# 1. Generate the datasets inside this file
# -----------------------------------------------------------------------------


def generate_population_profit_data(n_samples=100, random_state=42):
    """Create a reproducible single-feature dataset (city population vs profit)."""
    rng = np.random.default_rng(random_state)

    # Population of city in 10,000s (range: 5.0 to 22.0)
    x = rng.uniform(5.0, 22.0, size=n_samples)

    # True relationship: profit = 1.15 * population - 3.5 + Gaussian noise
    noise = rng.normal(0.0, 1.8, size=n_samples)
    y = 1.15 * x - 3.5 + noise

    return x, y


def generate_polynomial_data(n_samples=100, random_state=7):
    """Create a reproducible nonlinear synthetic dataset for regularized regression."""
    rng = np.random.default_rng(random_state)

    # Feature x in range [-1, 1]
    x = rng.uniform(-1.0, 1.0, size=n_samples)

    # True cubic underlying function + noise
    y = 0.5 * x**3 - 0.8 * x**2 - 0.2 * x + 0.6 + rng.normal(0.0, 0.1, size=n_samples)

    return x, y


# -----------------------------------------------------------------------------
# 2. Linear regression model
# -----------------------------------------------------------------------------


def compute_cost(X, y, w, b, *args):
    """Compute the unregularized linear regression mean squared error cost."""
    m = X.shape[0]
    predictions = X @ w + b
    errors = predictions - y
    return float(np.sum(errors**2) / (2.0 * m))


def compute_gradient(X, y, w, b, *args):
    """Compute the gradients of the unregularized linear regression cost."""
    m = X.shape[0]
    errors = (X @ w + b) - y

    dj_dw = (X.T @ errors) / m
    dj_db = float(np.sum(errors) / m)
    return dj_db, dj_dw


# -----------------------------------------------------------------------------
# 3. L2 regularization
# -----------------------------------------------------------------------------


def compute_cost_reg(X, y, w, b, lambda_=1.0):
    """Add the L2 penalty to the MSE cost; the bias is not regularized."""
    m = X.shape[0]
    regularization_cost = (lambda_ / (2.0 * m)) * np.sum(w**2)
    return compute_cost(X, y, w, b) + float(regularization_cost)


def compute_gradient_reg(X, y, w, b, lambda_=1.0):
    """Add the L2 regularization term to the weight gradients."""
    dj_db, dj_dw = compute_gradient(X, y, w, b)
    dj_dw = dj_dw + (lambda_ / X.shape[0]) * w
    return dj_db, dj_dw


# -----------------------------------------------------------------------------
# 4. Batch gradient descent
# -----------------------------------------------------------------------------


def gradient_descent(
    X,
    y,
    w_in,
    b_in,
    cost_function,
    gradient_function,
    alpha,
    num_iters,
    lambda_=0.0,
    print_progress=True,
):
    """Optimize weights and bias using batch gradient descent."""
    w = np.array(w_in, dtype=float).copy()
    b = float(b_in)
    cost_history = []

    report_every = max(1, num_iters // 10)

    for iteration in range(num_iters):
        dj_db, dj_dw = gradient_function(X, y, w, b, lambda_)

        w -= alpha * dj_dw
        b -= alpha * dj_db

        cost = cost_function(X, y, w, b, lambda_)
        cost_history.append(cost)

        if print_progress and (
            iteration % report_every == 0 or iteration == num_iters - 1
        ):
            print(f"Iteration {iteration:5}: Cost {cost:.6f}")

    return w, b, cost_history


# -----------------------------------------------------------------------------
# 5. Prediction and feature engineering
# -----------------------------------------------------------------------------


def predict(X, w, b):
    """Predict continuous targets for input matrix X."""
    return X @ w + b


def map_feature_1d(x, degree=POLYNOMIAL_DEGREE):
    """Generate 1D polynomial features [x, x^2, ..., x^degree]."""
    x = np.asarray(x).reshape(-1, 1)
    features = [x**p for p in range(1, degree + 1)]
    return np.hstack(features)


# -----------------------------------------------------------------------------
# 6. Visualization
# -----------------------------------------------------------------------------


def plot_data(x, y, title):
    """Plot single-feature dataset."""
    plt.scatter(x, y, marker="x", color="red", label="Training data")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.25)


# -----------------------------------------------------------------------------
# 7. Basic linear regression: generated population-profit dataset
# -----------------------------------------------------------------------------


def run_basic_linear_regression():
    """Train and evaluate linear regression on generated population data."""
    print("\n" + "=" * 72)
    print("BASIC LINEAR REGRESSION - POPULATION VS PROFIT DATASET")
    print("=" * 72)

    x_raw, y_train = generate_population_profit_data()
    X_train = x_raw.reshape(-1, 1)
    m, n = X_train.shape

    print("Dataset shape:", X_train.shape)
    print("Labels shape:", y_train.shape)
    print("Initial cost:", round(compute_cost(X_train, y_train, np.zeros(n), 0.0), 4))

    plt.figure(figsize=(7, 5))
    plot_data(x_raw, y_train, "City Population vs Monthly Profit")
    plt.show()

    initial_w = np.zeros(n)
    initial_b = 0.0

    w, b, cost_history = gradient_descent(
        X_train,
        y_train,
        initial_w,
        initial_b,
        compute_cost,
        compute_gradient,
        alpha=0.01,
        num_iters=1500,
        lambda_=0.0,
    )

    print("\nLearned weight:", w)
    print("Learned bias:", b)
    print(f"Final cost: {cost_history[-1]:.4f}")

    plt.figure(figsize=(7, 5))
    plot_data(x_raw, y_train, "Linear Regression Fit")
    sort_idx = np.argsort(x_raw)
    plt.plot(x_raw[sort_idx], predict(X_train[sort_idx], w, b), color="blue", label="Model prediction")
    plt.legend()
    plt.show()

    plt.figure(figsize=(7, 4))
    plt.plot(cost_history)
    plt.xlabel("Iteration")
    plt.ylabel("Cost J(w, b)")
    plt.title("Linear Regression Cost History")
    plt.grid(alpha=0.25)
    plt.show()

    return w, b


# -----------------------------------------------------------------------------
# 8. Regularized linear regression: generated polynomial dataset
# -----------------------------------------------------------------------------


def run_regularized_linear_regression(lambda_=1.0):
    """Train polynomial linear regression with L2 regularization."""
    print("\n" + "=" * 72)
    print("REGULARIZED LINEAR REGRESSION - POLYNOMIAL SYNTHETIC DATASET")
    print("=" * 72)

    x_raw, y_train = generate_polynomial_data()
    X_mapped = map_feature_1d(x_raw, degree=POLYNOMIAL_DEGREE)

    print("Original feature shape:", x_raw.shape)
    print("Mapped feature shape:", X_mapped.shape)

    plt.figure(figsize=(7, 5))
    plot_data(x_raw, y_train, "Synthetic Polynomial Data")
    plt.show()

    initial_w = np.zeros(X_mapped.shape[1])
    initial_b = 0.0

    w, b, cost_history = gradient_descent(
        X_mapped,
        y_train,
        initial_w,
        initial_b,
        compute_cost_reg,
        compute_gradient_reg,
        alpha=0.05,
        num_iters=5000,
        lambda_=lambda_,
    )

    print("\nRegularization parameter (lambda):", lambda_)
    print("Final regularized cost:", round(cost_history[-1], 6))

    plt.figure(figsize=(7, 5))
    plot_data(x_raw, y_train, f"Regularized Polynomial Fit (lambda={lambda_})")
    x_grid = np.linspace(x_raw.min(), x_raw.max(), 200)
    X_grid_mapped = map_feature_1d(x_grid, degree=POLYNOMIAL_DEGREE)
    plt.plot(x_grid, predict(X_grid_mapped, w, b), color="blue", label="Model prediction")
    plt.legend()
    plt.show()

    plt.figure(figsize=(7, 4))
    plt.plot(cost_history)
    plt.xlabel("Iteration")
    plt.ylabel("Regularized Cost")
    plt.title("Regularized Linear Regression Cost History")
    plt.grid(alpha=0.25)
    plt.show()

    return w, b


# -----------------------------------------------------------------------------
# 9. Run both models
# -----------------------------------------------------------------------------


def main():
    """Generate the data, then run both linear-regression examples."""
    run_basic_linear_regression()
    run_regularized_linear_regression(lambda_=1.0)


if __name__ == "__main__":
    main()
