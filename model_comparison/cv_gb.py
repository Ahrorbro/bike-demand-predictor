import sys, warnings; warnings.filterwarnings("ignore")
exec(open(sys.argv[2]).read().split("out = {}")[0].replace("sys.argv[1]", repr(sys.argv[1])))
for p in [dict(learning_rate=.05, max_iter=300), dict(learning_rate=.05, max_iter=300, max_depth=4), dict(learning_rate=.1, max_leaf_nodes=15, l2_regularization=1.0), dict(learning_rate=.03, max_iter=500, min_samples_leaf=40)]:
    m = HistGradientBoostingClassifier(random_state=0, **p); cv = tscv(m); m.fit(Xtr, ytr)
    print(p, "CV", round(cv,4), "test AUC", round(roc_auc_score(yte, m.predict_proba(Xte)[:,1]),4), "acc", round(accuracy_score(yte, m.predict(Xte)),4), flush=True)
m = make_pipeline(StandardScaler(), SVC(C=10)).fit(Xtr, ytr); print("SVM C=10 test AUC", round(roc_auc_score(yte, m.decision_function(Xte)),4), "acc", round(accuracy_score(yte, m.predict(Xte)),4), "recall", round(recall_score(yte, m.predict(Xte)),4))
