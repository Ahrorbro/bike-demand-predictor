import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
exec(open(sys.argv[2]).read().split("out = {}")[0].replace("sys.argv[1]", repr(sys.argv[1])))
from sklearn.calibration import CalibratedClassifierCV
for C in [0.3, 1, 3, 10]:
    print("SVM C=",C,"CV AUC", round(tscv(make_pipeline(StandardScaler(), SVC(C=C))),4), flush=True)
print("GB CV AUC", round(tscv(HistGradientBoostingClassifier(random_state=0)),4))
m = make_pipeline(StandardScaler(), SVC(C=1)).fit(Xtr, ytr); print("support vectors:", m[-1].n_support_.sum(), "of", len(Xtr))
# per-season-ish: how does each do on Sep / Oct / Nov
gb = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
mon = df[te].date.dt.month.values
for mm in [9,10,11]:
    k = mon==mm
    print(mm, "share high", round(yte[k].mean(),2), "GB AUC", round(roc_auc_score(yte[k], gb.predict_proba(Xte[k])[:,1]),3), "SVM AUC", round(roc_auc_score(yte[k], m.decision_function(Xte[k])),3))
