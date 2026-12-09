import sys, json, warnings, numpy as np, pandas as pd; warnings.filterwarnings("ignore")
exec(open(sys.argv[2]).read().split("out = {}")[0].replace("sys.argv[1]", repr(sys.argv[1])))
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
OUT = sys.argv[3]; F = list(X.columns)
# 1) real depth-3 tree on training months
t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xtr, ytr); tt = t.tree_
nodes = [dict(f=(F[tt.feature[i]] if tt.children_left[i] != -1 else None), thr=float(tt.threshold[i]), l=int(tt.children_left[i]), r=int(tt.children_right[i]),
              n=int(tt.n_node_samples[i]), high=float(tt.value[i][0][1] / tt.value[i][0].sum())) for i in range(tt.node_count)]
tree_auc = roc_auc_score(yte, t.predict_proba(Xte)[:, 1]); tree_acc = accuracy_score(yte, t.predict(Xte))
# 2) boosting learning curve on the honest split + "learning from mistakes" rows
gb = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
stages = list(gb.staged_predict_proba(Xte)); str_ = list(gb.staged_predict_proba(Xtr))
curve = [dict(n=k+1, test_acc=round(float(accuracy_score(yte, p[:,1] >= .5)),4), test_auc=round(float(roc_auc_score(yte, p[:,1])),4), train_acc=round(float(accuracy_score(ytr, q[:,1] >= .5)),4))
         for k, (p, q) in enumerate(zip(stages, str_))]
base_p = float(1/(1+np.exp(-np.ravel(gb._baseline_prediction)[0])))
dte = df[te].reset_index(drop=True)
pick = []
for cond in [(dte.hour==18)&(dte.temp>18)&(dte.rain==0), (dte.hour==4), (dte.hour==8)&(dte.weekend==0)&(dte.temp>12), (dte.hour==14)&(dte.rain>0), (dte.hour==19)&(dte.temp<5)]:
    idx = np.where(cond.values)[0]
    if len(idx): pick.append(int(idx[len(idx)//2]))
mist = []
for i in pick:
    r = dte.iloc[i]
    mist.append(dict(date=r.date.strftime("%a %d %b %Y"), hour=int(r.hour), temp=float(r.temp), rain=float(r.rain), count=int(r["count"]), high=int(yte.iloc[i]),
                     probs=[round(base_p,3)] + [round(float(stages[k-1][i,1]),3) for k in [1,2,5,10,25,50,100]]))
# 3) 2-feature maps: temperature x hour, five model families
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
X2tr = df[tr][["temp","hour"]].values; X2te = df[te][["temp","hour"]].values
fam = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
       "tree": DecisionTreeClassifier(max_depth=3, random_state=0),
       "knn": make_pipeline(StandardScaler(), KNeighborsClassifier(31)),
       "svm": make_pipeline(StandardScaler(), SVC(C=10, probability=True, random_state=0)),
       "boost": HistGradientBoostingClassifier(random_state=0)}
temps = np.arange(-16, 38.1, 1.5); hours = np.arange(0, 24)
G = np.array([[tp, h] for h in hours for tp in temps])
maps = {}
for k, m in fam.items():
    m.fit(X2tr, ytr); maps[k] = dict(grid=[round(float(v),2) for v in m.predict_proba(G)[:,1]],
                                     auc=round(float(roc_auc_score(yte, m.predict_proba(X2te)[:,1])),3), acc=round(float(accuracy_score(yte, m.predict(X2te))),3))
rng = np.random.RandomState(1); si = rng.choice(len(X2tr), 700, replace=False)
pts = [[float(X2tr[i,0]), int(X2tr[i,1]), int(ytr.iloc[i])] for i in si]
# 4) kNN: training rows (raw) + scaler stats
Xa = Xtr.values.astype(float); mu = Xa.mean(0); sd = Xa.std(0); sd[sd == 0] = 1
rows = [[round(v, 2) for v in df[tr][num].iloc[i].values.tolist()] + [int(df[tr].hour.iloc[i]), int(df[tr]["count"].iloc[i]), int(ytr.iloc[i]), df[tr].date.iloc[i].strftime("%d %b")] for i in range(len(Xtr))]
json.dump(dict(features=F, tree=nodes, tree_auc=round(tree_auc,3), tree_acc=round(tree_acc,3), curve=curve, base_p=round(base_p,4), mistakes=mist,
               maps=dict(temps=temps.tolist(), hours=hours.tolist(), models=maps, pts=pts), knn=dict(num=num, mu=mu.round(5).tolist(), sd=sd.round(5).tolist(), rows=rows),
               threshold=TH), open(OUT, "w"), separators=(",", ":"))
print("tree", round(tree_auc,3), "maps", {k: (v["auc"], v["acc"]) for k, v in maps.items()}, "mistakes", len(mist), "base_p", round(base_p,3))
print("curve@1,10,100", curve[0], curve[9], curve[99])
