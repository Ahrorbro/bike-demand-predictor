"""k-Nearest Neighbours written from scratch (NumPy only).

Idea: to classify a new hour, find the k most similar hours in the training data
(similar = small Euclidean distance between their feature vectors) and let them vote.
P(high) = share of the k neighbours that were high-demand hours.

Why scaling matters: distance adds up squared differences over all features.
Visibility ranges 0 to 2000 while rain ranges 0 to 35, so without scaling visibility
dominates the distance and the hour one-hot columns (0/1) barely count. Standardizing
puts every feature on the same scale (mean 0, standard deviation 1).
"""
import numpy as np


class StandardScalerScratch:
    """z = (x - mean) / std, with mean and std learned on the TRAINING data only."""

    def fit(self, X):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)            # population std (ddof=0), same as scikit-learn
        self.std[self.std == 0] = 1.0        # a constant column: avoid dividing by zero
        return self

    def transform(self, X):
        return (X - self.mean) / self.std


class KNNScratch:
    def __init__(self, k=31):
        self.k = k

    def fit(self, X, y):
        # kNN is a "lazy" learner: training = just remembering the data.
        self.X = np.asarray(X, float)
        self.y = np.asarray(y, int)
        return self

    def _distances(self, Xq):
        # Euclidean distance between every query row and every training row:
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b   (vectorized, no Python loops)
        sq = (Xq ** 2).sum(1)[:, None] + (self.X ** 2).sum(1)[None, :] - 2 * Xq @ self.X.T
        return np.sqrt(np.maximum(sq, 0))

    def predict_proba(self, Xq, batch=500):
        Xq = np.asarray(Xq, float)
        out = np.empty(len(Xq))
        for s in range(0, len(Xq), batch):                # batches keep memory small
            d = self._distances(Xq[s:s + batch])
            nearest = np.argsort(d, axis=1, kind="stable")[:, :self.k]   # indices of the k closest
            out[s:s + batch] = self.y[nearest].mean(axis=1)              # share of neighbours that are "high"
        return out

    def predict(self, Xq):
        # majority vote: with k = 31 (odd) there is never a tie
        return (self.predict_proba(Xq) > 0.5).astype(int)
