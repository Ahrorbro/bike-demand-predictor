import sys, warnings; warnings.filterwarnings("ignore")
exec(open(sys.argv[2]).read().split("out = {}")[0].replace("sys.argv[1]", repr(sys.argv[1])))
from sklearn.inspection import permutation_importance
gb = HistGradientBoostingClassifier(random_state=0).fit(Xtr, ytr)
r = permutation_importance(gb, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=0)
imp = pd.Series(r.importances_mean, index=X.columns)
hour = imp[[c for c in X.columns if c.startswith("h_")]].sum()
imp = imp.drop([c for c in X.columns if c.startswith("h_")]); imp["hour (all 24)"] = hour
print(imp.sort_values(ascending=False).round(3).head(8))
