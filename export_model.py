"""Train the project's gradient boosting model and export it to JSON for the browser app.
Same cleaning / label / features as 04_Analysis_Notebook.ipynb."""
import json, sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, confusion_matrix, accuracy_score, recall_score, precision_score

DATA = sys.argv[1]; OUT = sys.argv[2]
raw = pd.read_csv(DATA, encoding="latin1")
raw.columns = ["date","count","hour","temp","humidity","wind","visibility","dew_point",
               "solar","rain","snow","season","holiday","functioning_day"]
raw["date"] = pd.to_datetime(raw["date"], dayfirst=True)
df = raw[raw.functioning_day == "Yes"].copy().reset_index(drop=True)
df["weekend"] = (df.date.dt.dayofweek >= 5).astype(int)
df["holiday"] = (df.holiday == "Holiday").astype(int)
SPLIT = pd.Timestamp("2018-09-01")
train, test = df[df.date < SPLIT], df[df.date >= SPLIT]
THRESHOLD = float(train["count"].quantile(0.75))           # 997.25 – training data only (no leakage)
df["high"] = (df["count"] > THRESHOLD).astype(int)
num = ["temp","humidity","wind","visibility","dew_point","solar","rain","snow","holiday","weekend"]
hd = lambda d: pd.get_dummies(d.hour, prefix="h").reindex(columns=[f"h_{i}" for i in range(24)], fill_value=0).astype(int)
X = pd.concat([df[num], hd(df)], axis=1); y = df.high; FEATURES = list(X.columns)
tr, te = df.date < SPLIT, df.date >= SPLIT

# 1) evaluation model = exactly the report's model (train Dec–Aug, test Sep–Nov)
ev = HistGradientBoostingClassifier(random_state=0).fit(X[tr], y[tr])
pe = ev.predict_proba(X[te])[:, 1]
report = dict(accuracy=accuracy_score(y[te], pe >= .5), precision=precision_score(y[te], pe >= .5),
              recall=recall_score(y[te], pe >= .5), roc_auc=roc_auc_score(y[te], pe))
print("report model check:", {k: round(v, 4) for k, v in report.items()})

# 2) monthly retraining simulation (implementation-phase idea): train on all earlier months, predict the next month
months = sorted(df.date.dt.to_period("M").unique()); oof_p, oof_y = [], []
for m in months[3:]:          # need some summer/peak data before the first prediction
    a = df.date.dt.to_period("M") < m; b = df.date.dt.to_period("M") == m
    if y[a].nunique() < 2: continue
    mm = HistGradientBoostingClassifier(random_state=0).fit(X[a], y[a])
    oof_p.append(mm.predict_proba(X[b])[:, 1]); oof_y.append(y[b].values)
oof_p, oof_y = np.concatenate(oof_p), np.concatenate(oof_y)
cuts = np.round(np.arange(0.05, 0.96, 0.05), 2); costs = []
for c in cuts:
    tn, fp, fn, tp = confusion_matrix(oof_y, (oof_p >= c).astype(int)).ravel(); costs.append((5 * fn + fp, c, fn, fp, tp / (tp + fn)))
best = min(costs)
print("monthly-retrain AUC:", round(roc_auc_score(oof_y, oof_p), 4), "| cost-best cut-off:", best)

# 3) app model = retrained on ALL 12 months (fixes the autumn drift found in the report)
app = HistGradientBoostingClassifier(random_state=0).fit(X, y)
trees = []
for it in app._predictors:
    nodes = it[0].nodes
    trees.append([[int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"]), int(n["is_leaf"]), float(n["value"])] for n in nodes])
base = float(np.ravel(app._baseline_prediction)[0])

def js_like(row):
    s = base
    for t in trees:
        i = 0
        while not t[i][4]:
            i = t[i][2] if row[t[i][0]] <= t[i][1] else t[i][3]
        s += t[i][5]
    return 1 / (1 + np.exp(-s))
sample = X.sample(400, random_state=1).values
diff = max(abs(js_like(r) - p) for r, p in zip(sample, app.predict_proba(sample)[:, 1]))
print("export check, max |diff| vs sklearn:", diff); assert diff < 1e-9

# typical values per month & hour for the "fill typical weather" button
mon = df.assign(month=df.date.dt.month).groupby("month")[["temp","humidity","wind","visibility","dew_point","solar","rain","snow"]].median().round(1)
solar_h = df.groupby("hour")["solar"].median().round(2)
avg_h = df.groupby("hour")["count"].mean().round(0)
json.dump(dict(features=FEATURES, base=base, trees=trees, threshold=THRESHOLD,
               cutoff_cost=float(best[1]), cost_info=dict(cutoff=float(best[1]), missed=int(best[2]), false_alarms=int(best[3]), recall=float(best[4])),
               monthly_auc=float(roc_auc_score(oof_y, oof_p)), report=report, report_results_note="from results.json",
               typical=mon.to_dict(orient="index"), solar_by_hour=solar_h.to_dict(), avg_by_hour=avg_h.to_dict(),
               ranges={c: [float(df[c].min()), float(df[c].max())] for c in num[:8]}, n_rows=len(df)),
          open(OUT, "w"))
print("trees:", len(trees), "| saved", OUT)
