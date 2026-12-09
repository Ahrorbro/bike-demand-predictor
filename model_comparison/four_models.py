"""The four models compared in the proposal: gradient boosting, kNN, decision tree, logistic regression.

Same data, same time split (train Dec-Aug, test Sep-Nov), same settings as analysis.ipynb.
Writes model_comparison/four_models.json with test metrics, time-series CV ROC-AUC and confusion matrices.

Run from the repository root:   python model_comparison/four_models.py
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "from_scratch"))
from data_prep import load
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix)

Xtr, ytr, Xte, yte, names, threshold = load(os.path.join(os.path.dirname(__file__), "..", "data", "SeoulBikeData_raw.csv"))

MODELS = {
    "Gradient boosting":   HistGradientBoostingClassifier(random_state=0),
    "kNN (k=31)":          make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=31)),
    "Decision tree (depth 5)": DecisionTreeClassifier(max_depth=5, random_state=0),
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
}


def cv_auc(model):
    """Time-series cross-validation on the training months only (folds with one class are skipped)."""
    scores = []
    for a, b in TimeSeriesSplit(n_splits=5).split(Xtr):
        if len(set(ytr[a])) < 2 or len(set(ytr[b])) < 2:
            continue
        model.fit(Xtr[a], ytr[a])
        scores.append(roc_auc_score(ytr[b], model.predict_proba(Xtr[b])[:, 1]))
    return float(np.mean(scores))


out = {}
for name, model in MODELS.items():
    cv = cv_auc(model)
    model.fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    pred = model.predict(Xte)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    out[name] = dict(Accuracy=accuracy_score(yte, pred), Precision=precision_score(yte, pred),
                     Recall=recall_score(yte, pred), F1=f1_score(yte, pred), ROC_AUC=roc_auc_score(yte, prob),
                     CV_AUC=cv, confusion=dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp)))
    r = out[name]
    print(f"{name:26s} acc {r['Accuracy']:.3f}  prec {r['Precision']:.3f}  rec {r['Recall']:.3f}  "
          f"F1 {r['F1']:.3f}  AUC {r['ROC_AUC']:.3f}  CV-AUC {cv:.3f}  | TN {tn} FP {fp} FN {fn} TP {tp}")

json.dump(dict(threshold=threshold, n_train=int(len(ytr)), n_test=int(len(yte)),
               test_high=int(yte.sum()), models=out),
          open(os.path.join(os.path.dirname(__file__), "four_models.json"), "w"), indent=1)
