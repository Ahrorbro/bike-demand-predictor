"""Gradient boosting for binary classification, written from scratch (NumPy only).

It follows the algorithm of scikit-learn's HistGradientBoostingClassifier (the model used in
this project) with its default settings:
    100 trees, learning rate 0.1, at most 31 leaves per tree, at least 20 rows per leaf,
    log-loss, every feature binned into at most 255 bins.

THE IDEA IN 5 LINES
  1. Start from the same guess for every hour: log-odds of the share of "high" hours in training.
  2. For every hour compute how wrong we are:  gradient g = p - y  (p = current predicted probability).
  3. Fit a small regression TREE that groups hours with similar errors.
     Each leaf outputs a correction  -0.1 * sum(g) / sum(h),  where  h = p(1 - p).
  4. Add the tree's corrections to the score (the log-odds) of every hour.
  5. Repeat 100 times. Final probability = sigmoid(start + tree_1 + ... + tree_100).
Every new tree concentrates on the hours the previous trees still get wrong.
"""
import heapq
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


# ───────────────────────────── 1. Binning ─────────────────────────────
class Binner:
    """Turn each feature into small integers 0..254 ("bins"), as HistGradientBoosting does.
    Then a tree only has to try up to 254 thresholds per feature instead of every distinct value."""

    def __init__(self, max_bins=255):
        self.max_bins = max_bins

    def fit(self, X):
        self.thresholds = []
        for col in X.T:
            distinct = np.unique(col)
            if len(distinct) <= self.max_bins:                 # few values: cut halfway between neighbours
                cuts = (distinct[:-1] + distinct[1:]) / 2
            else:                                              # many values: cut at percentiles
                pct = np.linspace(0, 100, self.max_bins + 1)[1:-1]
                cuts = np.unique(np.percentile(col, pct, method="averaged_inverted_cdf"))
            self.thresholds.append(cuts)
        return self

    def transform(self, X):
        # bin index = number of cut points strictly below the value
        return np.column_stack([np.searchsorted(t, X[:, j], side="left")
                                for j, t in enumerate(self.thresholds)]).astype(np.int32)


# ─────────────────── 2. One regression tree (grown best-first) ───────────────────
class Node:
    def __init__(self, idx, G, H, depth):
        self.idx, self.G, self.H, self.depth = idx, G, H, depth   # rows in node, sum of gradients, sum of hessians
        self.feature = self.bin = self.gain = None
        self.left = self.right = None
        self.value = 0.0

    def __lt__(self, other):          # heapq pops the node with the LARGEST gain first
        return self.gain > other.gain


class TreeScratch:
    def __init__(self, max_leaf_nodes=31, min_samples_leaf=20, learning_rate=0.1, min_hessian=1e-3):
        self.max_leaf_nodes, self.min_samples_leaf = max_leaf_nodes, min_samples_leaf
        self.lr, self.min_hessian = learning_rate, min_hessian

    @staticmethod
    def _score(G, H):
        # How good a leaf is: G^2 / H (bigger = better). This comes from the 2nd-order (Newton)
        # approximation of the log-loss; the leaf's best output is -G / H.
        return G * G / H

    def _best_split(self, node):
        """Try every feature and every bin threshold; return the split that reduces the loss most."""
        idx = node.idx
        n = len(idx)
        if n < 2 * self.min_samples_leaf or node.H < self.min_hessian:
            return False
        nb = self.n_bins
        flat = (self.binned[idx] + self.offsets).ravel()
        # Histograms: per feature and bin, the sum of g, the sum of h and the row count (one bincount for all features)
        hg = np.bincount(flat, weights=np.repeat(self.g[idx], self.F), minlength=self.F * nb).reshape(self.F, nb)
        hh = np.bincount(flat, weights=np.repeat(self.h[idx], self.F), minlength=self.F * nb).reshape(self.F, nb)
        hc = np.bincount(flat, minlength=self.F * nb).reshape(self.F, nb)
        # left side = all bins <= threshold  ->  cumulative sums
        GL, HL, CL = hg.cumsum(1)[:, :-1], hh.cumsum(1)[:, :-1], hc.cumsum(1)[:, :-1]
        GR, HR, CR = node.G - GL, node.H - HL, n - CL
        ok = (CL >= self.min_samples_leaf) & (CR >= self.min_samples_leaf) & \
             (HL >= self.min_hessian) & (HR >= self.min_hessian)
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = self._score(GL, HL) + self._score(GR, HR) - self._score(node.G, node.H)
        gain = np.where(ok, gain, -np.inf)
        f, b = np.unravel_index(np.argmax(gain), gain.shape)     # first best (feature order, then bin order)
        if not gain[f, b] > 0:
            return False
        node.feature, node.bin, node.gain = int(f), int(b), float(gain[f, b])
        return True

    def fit(self, binned, g, h, n_bins):
        self.binned, self.g, self.h = binned, g, h
        self.n_bins, self.F = n_bins, binned.shape[1]
        self.offsets = np.arange(self.F) * n_bins
        root = Node(np.arange(len(g)), g.sum(), h.sum(), 0)
        self.root, leaves, heap = root, 1, []
        if self._best_split(root):
            heap.append(root)
        else:
            self._make_leaf(root)
        # Best-first growth: always split the leaf whose split helps the most, until 31 leaves.
        while heap and leaves < self.max_leaf_nodes:
            node = heapq.heappop(heap)
            go_left = self.binned[node.idx, node.feature] <= node.bin
            li, ri = node.idx[go_left], node.idx[~go_left]
            node.left = Node(li, g[li].sum(), h[li].sum(), node.depth + 1)
            node.right = Node(ri, g[ri].sum(), h[ri].sum(), node.depth + 1)
            leaves += 1
            for child in (node.left, node.right):
                if self._best_split(child):
                    heapq.heappush(heap, child)
                else:
                    self._make_leaf(child)
        for node in heap:                       # leaf limit reached: the rest become leaves
            self._make_leaf(node)
        self._flatten()
        del self.binned, self.g, self.h
        return self

    def _make_leaf(self, node):
        node.feature = None
        node.value = -self.lr * node.G / (node.H + 1e-15)    # Newton step, shrunk by the learning rate

    def _flatten(self):
        """Store the tree as arrays so prediction is fast."""
        feats, bins, lefts, rights, vals, stack, nodes = [], [], [], [], [], [self.root], []
        while stack:
            n = stack.pop(); n.id = len(nodes); nodes.append(n)
            if n.feature is not None:
                stack += [n.right, n.left]
        for n in nodes:
            leaf = n.feature is None
            feats.append(-1 if leaf else n.feature); bins.append(-1 if leaf else n.bin)
            lefts.append(-1 if leaf else n.left.id); rights.append(-1 if leaf else n.right.id); vals.append(n.value)
        self.feat, self.bin_thr = np.array(feats), np.array(bins)
        self.left_id, self.right_id, self.value = np.array(lefts), np.array(rights), np.array(vals)
        self.n_leaves = int((self.feat == -1).sum())

    def predict_binned(self, binned):
        node = np.zeros(len(binned), dtype=int)
        while True:
            internal = self.feat[node] != -1
            if not internal.any():
                return self.value[node]
            r = np.where(internal)[0]
            f = self.feat[node[r]]
            go_left = binned[r, f] <= self.bin_thr[node[r]]
            node[r] = np.where(go_left, self.left_id[node[r]], self.right_id[node[r]])


# ───────────────────── 3. Boosting: add 100 trees one by one ─────────────────────
class GradientBoostingScratch:
    def __init__(self, n_trees=100, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20, max_bins=255):
        self.n_trees, self.lr = n_trees, learning_rate
        self.max_leaf_nodes, self.min_samples_leaf, self.max_bins = max_leaf_nodes, min_samples_leaf, max_bins

    def fit(self, X, y, verbose=False):
        y = np.asarray(y, float)
        self.binner = Binner(self.max_bins).fit(X)
        binned = self.binner.transform(X)
        n_bins = max(len(t) for t in self.binner.thresholds) + 1

        p0 = y.mean()
        self.base = np.log(p0 / (1 - p0))            # step 1: start with log-odds of the base rate
        raw = np.full(len(y), self.base)
        self.trees, self.train_loss = [], []
        for m in range(self.n_trees):
            p = sigmoid(raw)
            g = (p - y).astype(np.float32).astype(float)            # step 2: gradient of log-loss
            h = (p * (1 - p)).astype(np.float32).astype(float)      #         and its 2nd derivative (hessian)
            tree = TreeScratch(self.max_leaf_nodes, self.min_samples_leaf, self.lr).fit(binned, g, h, n_bins)  # step 3
            raw += tree.predict_binned(binned)                      # step 4: add the corrections
            self.trees.append(tree)
            loss = -np.mean(y * np.log(sigmoid(raw)) + (1 - y) * np.log(1 - sigmoid(raw)))
            self.train_loss.append(loss)
            if verbose and (m < 3 or (m + 1) % 20 == 0):
                print(f"tree {m+1:3d}: {tree.n_leaves} leaves, training log-loss = {loss:.4f}")
        return self

    def decision_function(self, X):
        binned = self.binner.transform(X)
        raw = np.full(len(X), self.base)
        for t in self.trees:
            raw += t.predict_binned(binned)
        return raw

    def predict_proba(self, X):
        return sigmoid(self.decision_function(X))              # step 5

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
