"""Decision tree classifier written from scratch (NumPy only), max depth 5 as in the project.

Logic: ask yes/no questions like "temp <= 13.1?" that split the hours into purer groups.
- Purity is measured with the Gini impurity:  Gini = 1 - p_high^2 - p_normal^2
  (0 = all hours in the group have the same label, 0.5 = a 50/50 mix).
- At each node, try EVERY feature and EVERY threshold (halfway between neighbouring values) and
  keep the split with the lowest weighted Gini of the two children.
- Stop at depth 5, or when a node is already pure. Leaf output = share of high hours in that leaf.
"""
import numpy as np


def gini(pos, n):
    p = pos / n
    return 1 - p ** 2 - (1 - p) ** 2


class DecisionTreeScratch:
    def __init__(self, max_depth=5):
        self.max_depth = max_depth

    def _best_split(self, X, y):
        n = len(y)
        best = (np.inf, None, None)                      # (weighted gini, feature, threshold)
        for f in range(X.shape[1]):
            order = np.argsort(X[:, f], kind="stable")
            xs, ys = X[order, f], y[order]
            pos_left = np.cumsum(ys)[:-1]                # high hours on the left for each cut position
            n_left = np.arange(1, n)
            valid = xs[1:] > xs[:-1]                     # only cut between DIFFERENT values
            if not valid.any():
                continue
            pl, nl = pos_left[valid], n_left[valid]
            pr, nr = ys.sum() - pl, n - nl
            score = (nl * gini(pl, nl) + nr * gini(pr, nr)) / n
            i = np.argmin(score)
            if score[i] < best[0] - 1e-12:
                cut = np.where(valid)[0][i]
                best = (score[i], f, (xs[cut] + xs[cut + 1]) / 2)
        return best

    def _grow(self, X, y, depth):
        node = {"p": y.mean(), "n": len(y)}
        if depth >= self.max_depth or y.min() == y.max():
            return node                                  # leaf
        score, f, thr = self._best_split(X, y)
        if f is None or score >= gini(y.sum(), len(y)) - 1e-12:
            return node
        left = X[:, f] <= thr
        node.update(feature=f, threshold=thr,
                    left=self._grow(X[left], y[left], depth + 1),
                    right=self._grow(X[~left], y[~left], depth + 1))
        return node

    def fit(self, X, y):
        self.root = self._grow(np.asarray(X, float), np.asarray(y, int), 0)
        return self

    def _proba_one(self, x):
        node = self.root
        while "feature" in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["p"]

    def predict_proba(self, X):
        return np.array([self._proba_one(x) for x in np.asarray(X, float)])

    def predict(self, X):
        return (self.predict_proba(X) > 0.5).astype(int)

    def rules(self, names, node=None, depth=0, max_depth=2):
        """Print the top of the tree as if-then rules."""
        node = self.root if node is None else node
        pad = "    " * depth
        if "feature" not in node:
            return [f"{pad}-> P(high) = {node['p']:.2f}  ({node['n']} hours)"]
        if depth > max_depth:
            return [f"{pad}..."]
        f, t = names[node["feature"]], node["threshold"]
        return ([f"{pad}if {f} <= {t:.2f}:"] + self.rules(names, node["left"], depth + 1, max_depth)
                + [f"{pad}else:"] + self.rules(names, node["right"], depth + 1, max_depth))
