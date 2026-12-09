"""Logistic regression written from scratch (NumPy only).

Model:   P(high) = sigmoid(b + w1*x1 + ... + w34*x34),   sigmoid(z) = 1 / (1 + e^-z)
Each weight says how much one feature pushes the log-odds of "high demand" up or down.

Training = find w and b that minimise
    sum of log-loss  +  (1 / (2C)) * ||w||^2        (C = 1, the same L2 penalty scikit-learn uses)
The loss is convex (one minimum), so Newton's method finds the same answer as scikit-learn:
    w_new = w - H^-1 * gradient,   gradient = X^T (p - y) + w / C,   H = X^T diag(p(1-p)) X + I / C
Features are standardized first (same as the project's pipeline).
"""
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class LogisticRegressionScratch:
    def __init__(self, C=1.0, max_iter=100, tol=1e-10):
        self.C, self.max_iter, self.tol = C, max_iter, tol

    def fit(self, X, y):
        n, d = X.shape
        A = np.hstack([np.ones((n, 1)), X])          # column of 1s = intercept b
        theta = np.zeros(d + 1)                      # [b, w1, ..., wd]
        reg = np.ones(d + 1) / self.C
        reg[0] = 0.0                                 # the intercept is not penalized
        for it in range(self.max_iter):
            p = sigmoid(A @ theta)
            grad = A.T @ (p - y) + reg * theta
            H = (A * (p * (1 - p))[:, None]).T @ A + np.diag(reg)
            step = np.linalg.solve(H, grad)
            theta -= step                            # Newton step
            if np.abs(step).max() < self.tol:
                break
        self.intercept_, self.coef_, self.n_iter_ = theta[0], theta[1:], it + 1
        return self

    def predict_proba(self, X):
        return sigmoid(self.intercept_ + X @ self.coef_)

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)
