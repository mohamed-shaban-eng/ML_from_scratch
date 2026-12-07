"""Logistic regression and L2-regularized logistic regression from scratch.

Both example datasets are generated inside this file, so no external CSV/TXT
files or data folder are required.
"""

import matplotlib.pyplot as plt
import numpy as np


POLYNOMIAL_DEGREE = 6


# -----------------------------------------------------------------------------
# 1. Generate the datasets inside this file
# -----------------------------------------------------------------------------


def generate_admission_data(n_samples=100, random_state=42):
    """Create a reproducible student-admission dataset with two exam scores."""
    rng = np.random.default_rng(random_state)

    # Two exam scores, each between 30 and 100.
    X = rng.uniform(30.0, 100.0, size=(n_samples, 2))

    # Generate admission probabilities from a linear logistic relationship.
    logits = 0.08 * X[:, 0] + 0.08 * X[:, 1] - 10.2
    probabilities = sigmoid(logits)
    y = rng.binomial(1, probabilities).astype(int)

    return X, y


def generate_microchip_data(n_samples=118, random_state=7):
    """Create a reproducible nonlinear microchip-quality dataset."""
    rng = np.random.default_rng(random_state)

    # Two test results in the range [-1, 1].
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
    x1 = X[:, 0]
    x2 = X[:, 1]

    # A nonlinear rule creates a curved decision boundary.
    logits = (
        1.2
        + 3.0 * x1 * x2
        - 2.5 * x1**2
        - 2.0 * x2**2
        + 1.2 * x1
        - 0.8 * x2
        - 1.0 * x1**2 * x2**2
    )
    probabilities = sigmoid(2.0 * logits)
    y = rng.binomial(1, probabilities).astype(int)

    return X, y


# -----------------------------------------------------------------------------
# 2. Logistic regression model
# -----------------------------------------------------------------------------


def sigmoid(z):
    """Compute the sigmoid activation: g(z) = 1 / (1 + exp(-z))."""
    z = np.asarray(z, dtype=float)
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def compute_cost(X, y, w, b, *args):
    """Compute the unregularized logistic regression cross-entropy cost."""
    m = X.shape[0]
    probabilities = sigmoid(X @ w + b)
    probabilities = np.clip(probabilities, 1e-12, 1.0 - 1e-12)

    losses = -y * np.log(probabilities) - (1.0 - y) * np.log(1.0 - probabilities)
    return float(np.sum(losses) / m)


def compute_gradient(X, y, w, b, *args):
    """Compute the gradients of the unregularized logistic cost."""
    m = X.shape[0]
    error = sigmoid(X @ w + b) - y

    dj_dw = (X.T @ error) / m
    dj_db = float(np.sum(error) / m)
    return dj_db, dj_dw


# -----------------------------------------------------------------------------
# 3. L2 regularization
# -----------------------------------------------------------------------------


def compute_cost_reg(X, y, w, b, lambda_=1.0):
    """Add the L2 penalty to the cost; the bias is not regularized."""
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
    """Predict class labels (0 or 1) using a probability threshold of 0.5."""
    probabilities = sigmoid(X @ w + b)
    return (probabilities >= 0.5).astype(int)


def map_feature(x1, x2, degree=POLYNOMIAL_DEGREE):
    """Generate polynomial features up to the specified degree."""
    x1 = np.asarray(x1).reshape(-1)
    x2 = np.asarray(x2).reshape(-1)
    features = []

    for power in range(1, degree + 1):
        for x2_power in range(power + 1):
            x1_power = power - x2_power
            features.append((x1**x1_power) * (x2**x2_power))

    return np.column_stack(features)


def accuracy_score(y_true, y_pred):
    """Return classification accuracy as a percentage."""
    return float(np.mean(y_true == y_pred) * 100.0)


# -----------------------------------------------------------------------------
# 6. Visualization
# -----------------------------------------------------------------------------


def plot_data(X, y, positive_label, negative_label, title):
    """Plot the original two-dimensional dataset and its two classes."""
    positive = y == 1
    negative = y == 0

    plt.scatter(X[positive, 0], X[positive, 1], marker="+", label=positive_label)
    plt.scatter(X[negative, 0], X[negative, 1], marker="o", label=negative_label)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.2)


def plot_decision_boundary(w, b, X_original, y, title, degree=POLYNOMIAL_DEGREE):
    """Plot the 0.5 probability boundary using the original input features."""
    x1_min = X_original[:, 0].min() - 0.1
    x1_max = X_original[:, 0].max() + 0.1
    x2_min = X_original[:, 1].min() - 0.1
    x2_max = X_original[:, 1].max() + 0.1

    grid_x1, grid_x2 = np.meshgrid(
        np.linspace(x1_min, x1_max, 250),
        np.linspace(x2_min, x2_max, 250),
    )
    grid = np.column_stack((grid_x1.ravel(), grid_x2.ravel()))

    if w.size == 2:
        grid_features = grid
    else:
        grid_features = map_feature(grid[:, 0], grid[:, 1], degree)

    probabilities = sigmoid(grid_features @ w + b).reshape(grid_x1.shape)

    plot_data(X_original, y, "Positive", "Negative", title)
    plt.contour(grid_x1, grid_x2, probabilities, levels=[0.5], linewidths=2)
    plt.xlim(x1_min, x1_max)
    plt.ylim(x2_min, x2_max)


# -----------------------------------------------------------------------------
# 7. Basic logistic regression: generated student-admission dataset
# -----------------------------------------------------------------------------


def run_basic_logistic_regression():
    """Train and evaluate logistic regression on generated admission data."""
    print("\n" + "=" * 72)
    print("BASIC LOGISTIC REGRESSION - STUDENT ADMISSION DATASET")
    print("=" * 72)

    X_train, y_train = generate_admission_data()
    m, n = X_train.shape

    print("Dataset shape:", X_train.shape)
    print("Labels shape:", y_train.shape)
    print("Initial cost:", round(compute_cost(X_train, y_train, np.zeros(n), 0.0), 4))

    plt.figure(figsize=(7, 5))
    plot_data(X_train, y_train, "Admitted", "Not admitted", "Student Admission Data")
    plt.show()

    np.random.seed(1)
    initial_w = 0.01 * (np.random.rand(n) - 0.5)
    initial_b = -8.0

    # A smaller learning rate is used because the exam-score features are
    # measured on a 0-100 scale.
    w, b, cost_history = gradient_descent(
        X_train,
        y_train,
        initial_w,
        initial_b,
        compute_cost,
        compute_gradient,
        alpha=0.0001,
        num_iters=10000,
        lambda_=0.0,
    )

    predictions = predict(X_train, w, b)

    print("\nLearned weights:", w)
    print("Learned bias:", b)
    print(f"Training accuracy: {accuracy_score(y_train, predictions):.2f}%")

    plt.figure(figsize=(7, 5))
    plot_decision_boundary(
        w, b, X_train, y_train, "Logistic Regression Decision Boundary"
    )
    plt.show()

    plt.figure(figsize=(7, 4))
    plt.plot(cost_history)
    plt.xlabel("Iteration")
    plt.ylabel("Cost")
    plt.title("Logistic Regression Cost History")
    plt.grid(alpha=0.2)
    plt.show()

    return w, b


# -----------------------------------------------------------------------------
# 8. Regularized logistic regression: generated microchip dataset
# -----------------------------------------------------------------------------


def run_regularized_logistic_regression(lambda_=0.01):
    """Train polynomial logistic regression with L2 regularization."""
    print("\n" + "=" * 72)
    print("REGULARIZED LOGISTIC REGRESSION - MICROCHIP DATASET")
    print("=" * 72)

    X_train, y_train = generate_microchip_data()
    X_mapped = map_feature(
        X_train[:, 0], X_train[:, 1], degree=POLYNOMIAL_DEGREE
    )

    print("Original feature shape:", X_train.shape)
    print("Mapped feature shape:", X_mapped.shape)

    plt.figure(figsize=(7, 5))
    plot_data(X_train, y_train, "Accepted", "Rejected", "Microchip Quality Data")
    plt.show()

    # Check regularized cost and gradient calculations.
    np.random.seed(1)
    check_w = np.random.rand(X_mapped.shape[1]) - 0.5
    check_b = 0.5
    check_lambda = 0.5

    print(
        "\nRegularized cost check:",
        compute_cost_reg(X_mapped, y_train, check_w, check_b, check_lambda),
    )

    check_dj_db, check_dj_dw = compute_gradient_reg(
        X_mapped, y_train, check_w, check_b, check_lambda
    )
    print("Regularized bias gradient:", check_dj_db)
    print("First four regularized weight gradients:", check_dj_dw[:4])

    # Initialize parameters for training.
    np.random.seed(1)
    initial_w = np.random.rand(X_mapped.shape[1]) - 0.5
    initial_b = 1.0

    w, b, cost_history = gradient_descent(
        X_mapped,
        y_train,
        initial_w,
        initial_b,
        compute_cost_reg,
        compute_gradient_reg,
        alpha=0.01,
        num_iters=10000,
        lambda_=lambda_,
    )

    predictions = predict(X_mapped, w, b)

    print("\nRegularization parameter (lambda):", lambda_)
    print("Final regularized cost:", round(cost_history[-1], 6))
    print(f"Training accuracy: {accuracy_score(y_train, predictions):.2f}%")

    plt.figure(figsize=(7, 5))
    plot_decision_boundary(
        w,
        b,
        X_train,
        y_train,
        "Regularized Logistic Regression Decision Boundary",
        degree=POLYNOMIAL_DEGREE,
    )
    plt.show()

    plt.figure(figsize=(7, 4))
    plt.plot(cost_history)
    plt.xlabel("Iteration")
    plt.ylabel("Regularized Cost")
    plt.title("Regularized Logistic Regression Cost History")
    plt.grid(alpha=0.2)
    plt.show()

    return w, b


# -----------------------------------------------------------------------------
# 9. Run both models
# -----------------------------------------------------------------------------


def main():
    """Generate the data, then run both logistic-regression examples."""
    run_basic_logistic_regression()
    run_regularized_logistic_regression(lambda_=0.01)


if __name__ == "__main__":
    main()
