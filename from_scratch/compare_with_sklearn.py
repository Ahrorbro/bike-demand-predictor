"""Check that the from-scratch models give the same results as scikit-learn.

Run from the repository root:   python from_scratch/compare_with_sklearn.py
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from data_prep import load
from knn_from_scratch import KNNScratch, StandardScalerScratch
from gradient_boosting_from_scratch import GradientBoostingScratch
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

Xtr, ytr, Xte, yte, names, th = load(sys.argv[1] if len(sys.argv) > 1 else "data/SeoulBikeData_raw.csv")
print(f"train {len(ytr)} rows, test {len(yte)} rows, threshold {th} bikes, {len(names)} features\n")


def metrics(p, yhat):
    return dict(Accuracy=accuracy_score(yte, yhat), Precision=precision_score(yte, yhat), Recall=recall_score(yte, yhat),
                F1=f1_score(yte, yhat), ROC_AUC=roc_auc_score(yte, p))


rows = {}
# kNN
sc = StandardScalerScratch().fit(Xtr)
t = time.time(); knn = KNNScratch(31).fit(sc.transform(Xtr), ytr); p_knn = knn.predict_proba(sc.transform(Xte))
rows["kNN from scratch (k=31)"] = metrics(p_knn, (p_knn > 0.5).astype(int))
sk_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(31)).fit(Xtr, ytr)
p_sk_knn = sk_knn.predict_proba(Xte)[:, 1]
rows["kNN scikit-learn (k=31)"] = metrics(p_sk_knn, sk_knn.predict(Xte))

# Gradient boosting
t = time.time(); gb = GradientBoostingScratch().fit(Xtr, ytr); fit_s = time.time() - t
p_gb = gb.predict_proba(Xte)
rows["Gradient boosting from scratch"] = metrics(p_gb, (p_gb >= 0.5).astype(int))
sk_gb = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
p_sk_gb = sk_gb.predict_proba(Xte)[:, 1]
rows["Gradient boosting scikit-learn"] = metrics(p_sk_gb, sk_gb.predict(Xte))

print(f"{'model':34s}" + "".join(f"{k:>10s}" for k in rows[next(iter(rows))]))
for n, r in rows.items():
    print(f"{n:34s}" + "".join(f"{v:10.4f}" for v in r.values()))

print("\nkNN: max |P(scratch) - P(sklearn)|               =", f"{np.abs(p_knn - p_sk_knn).max():.6f}")
print("kNN: test predictions that differ                  =", int(((p_knn > 0.5) != sk_knn.predict(Xte)).sum()), "of", len(yte))
print("Boosting: max |P(scratch) - P(sklearn)|            =", f"{np.abs(p_gb - p_sk_gb).max():.6f}")
print("Boosting: test predictions that differ             =", int(((p_gb >= 0.5) != sk_gb.predict(Xte)).sum()), "of", len(yte))
print(f"Boosting from scratch training time: {fit_s:.1f} s")
