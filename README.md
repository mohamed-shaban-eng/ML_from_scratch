# ML From Scratch

Machine learning algorithms implemented from scratch using only NumPy, with Matplotlib for visualization. No scikit-learn or other ML libraries.

The goal is to understand how the algorithms actually work: the cost function, the gradients, gradient descent, and L2 regularization.

## What's inside

| File | Description |
|---|---|
| `linear_regression_from_scratch.py` | Linear regression and L2-regularized polynomial regression |
| `logistic_regression_from_scratch.py` | Logistic regression and L2-regularized logistic regression with polynomial features |

### Linear regression
1. **Basic linear regression:** predicts a city's monthly profit from its population.
2. **Regularized polynomial regression:** fits a degree-6 polynomial to noisy data, with an L2 penalty to prevent overfitting.

### Logistic regression
1. **Basic logistic regression:** predicts student admission from two exam scores (linear decision boundary).
2. **Regularized logistic regression:** classifies microchips with a curved decision boundary using degree-6 polynomial features and L2 regularization.

## How it works

Both files share the same structure:
- Cost function (MSE for linear, cross-entropy for logistic)
- Gradient computation
- L2 regularization (the bias term is not regularized)
- Batch gradient descent
- Polynomial feature mapping
- Plots of the data, the fitted model or decision boundary, and the cost history

All datasets are generated inside the files with fixed random seeds, so results are reproducible and no data files are needed.

## Requirements

- Python 3.8+
- NumPy
- Matplotlib

```bash
pip install -r requirements.txt
```

## Usage

```bash
python linear_regression_from_scratch.py
python logistic_regression_from_scratch.py
```

Each script trains both of its models, prints the training progress, and shows the plots.

## Results

<!-- Add screenshots of the plots here, for example:
![Linear regression fit](images/linear_fit.png)
-->

## License

MIT