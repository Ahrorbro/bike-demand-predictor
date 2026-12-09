import sys, json, time, numpy as np, pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
raw = pd.read_csv(sys.argv[1], encoding="latin1")
raw.columns = ["date","count","hour","temp","humidity","wind","visibility","dew_point","solar","rain","snow","season","holiday","functioning_day"]
raw["date"] = pd.to_datetime(raw["date"], dayfirst=True)
df = raw[raw.functioning_day == "Yes"].copy().reset_index(drop=True)
df["weekend"] = (df.date.dt.dayofweek >= 5).astype(int); df["holiday"] = (df.holiday == "Holiday").astype(int)
SPLIT = pd.Timestamp("2018-09-01"); tr, te = df.date < SPLIT, df.date >= SPLIT
TH = float(df[tr]["count"].quantile(.75)); y = (df["count"] > TH).astype(int)
num = ["temp","humidity","wind","visibility","dew_point","solar","rain","snow","holiday","weekend"]
X = pd.concat([df[num], pd.get_dummies(df.hour, prefix="h").astype(int)], axis=1)
Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
def score(m):
    if hasattr(m, "predict_proba"):
        try: return m.predict_proba(Xte)[:, 1]
        except Exception: pass
    d = m.decision_function(Xte); return 1/(1+np.exp(-d))
def tscv(m):
    s=[]
    for a,b in TimeSeriesSplit(5).split(Xtr):
        if ytr.iloc[a].nunique()<2 or ytr.iloc[b].nunique()<2: continue
        m.fit(Xtr.iloc[a], ytr.iloc[a]); p = m.predict_proba(Xtr.iloc[b])[:,1] if hasattr(m,"predict_proba") else m.decision_function(Xtr.iloc[b]); s.append(roc_auc_score(ytr.iloc[b], p))
    return float(np.mean(s))
out = {}
# tune k with time-series CV on the training period only
kcv = {k: tscv(make_pipeline(StandardScaler(), KNeighborsClassifier(k))) for k in [5,15,31,51,101]}
bestk = max(kcv, key=kcv.get)
models = {
 f"kNN unscaled (k={bestk})": KNeighborsClassifier(bestk),
 f"kNN scaled (k={bestk})": make_pipeline(StandardScaler(), KNeighborsClassifier(bestk)),
 "SVM RBF (scaled, C=1)": make_pipeline(StandardScaler(), SVC(C=1, kernel="rbf")),
 "SVM linear (scaled)": make_pipeline(StandardScaler(), SVC(C=1, kernel="linear")),
 "Naive Bayes": GaussianNB(),
 "Gradient boosting (ours)": HistGradientBoostingClassifier(random_state=0),
}
for n, m in models.items():
    t=time.time(); m.fit(Xtr, ytr); tf=time.time()-t
    t=time.time(); p = score(m); tp=time.time()-t
    yh = m.predict(Xte)
    out[n] = dict(Accuracy=round(accuracy_score(yte,yh),4), Precision=round(precision_score(yte,yh,zero_division=0),4), Recall=round(recall_score(yte,yh),4),
                  F1=round(f1_score(yte,yh),4), ROC_AUC=round(roc_auc_score(yte,p),4), fit_s=round(tf,3), predict_ms_per_row=round(1000*tp/len(Xte),4))
    print(n, out[n], flush=True)
json.dump(dict(knn_k_cv={str(k):round(v,4) for k,v in kcv.items()}, best_k=bestk, models=out), open(sys.argv[2],"w"), indent=1)
print("k CV:", kcv)
