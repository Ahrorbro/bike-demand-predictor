# Identify High-Demand Rental Periods: Seoul Bike Sharing

**Live app:** https://ahrorbro.github.io/bike-demand-predictor/
**Interactive explainer:** https://ahrorbro.github.io/bike-demand-predictor/explainer/

Data Science course project: Ahrorbek Xaldaraliyev (260415), group AF2-13.

You enter an hour, a type of day and the weather. The model predicts whether Seoul bike-sharing demand in that hour will be **high** (more than 997 bikes, a threshold set on the training data) or **normal**, and gives a probability.

## Results (test on unseen months, Sep–Nov 2018)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Gradient boosting (chosen)** | 0.833 | 0.903 | 0.662 | 0.764 | 0.932 |
| SVM RBF (scaled) | 0.843 | 0.948 | 0.650 | 0.772 | 0.960 |
| kNN scaled (k=31) | 0.831 | 0.909 | 0.652 | 0.759 | 0.946 |
| SVM linear (scaled) | 0.784 | 0.917 | 0.518 | 0.662 | 0.927 |
| Naive Bayes | 0.754 | 0.626 | 0.989 | 0.767 | 0.924 |
| kNN unscaled (k=31) | 0.717 | 0.755 | 0.456 | 0.569 | 0.773 |

An honest note: a tuned RBF SVM ties gradient boosting in time-series cross-validation (about 0.91) and beats it on the autumn test, mostly in November. We kept `HistGradientBoostingClassifier` because it:
- gives probabilities, which the cost-based cut-off needs;
- is easier to explain;
- needs no feature scaling;
- is light enough to run in the browser.

## How the algorithms work: kNN and gradient boosting written from scratch

`from_scratch/` contains the three models compared in the proposal (gradient boosting, kNN and a decision tree), plus logistic regression as an extra, each written by hand in NumPy without scikit-learn. On the project data they give **the same predictions** as the scikit-learn models: 0 of 1,937 test hours differ. For logistic regression the probabilities differ by at most 0.004, only because scikit-learn's solver stops at tolerance 1e-4; when it is run to full convergence the gap is below 1e-6.

| File | What it shows |
|---|---|
| [`walkthrough.ipynb`](from_scratch/walkthrough.ipynb) | **Start here.** Both algorithms step by step on real hours: distances and votes, gradients, the first tree's splits, one hour's score after each tree, the loss curve |
| [`knn_from_scratch.py`](from_scratch/knn_from_scratch.py) | Standardization, vectorized Euclidean distance, the 31 nearest neighbours, majority vote |
| [`decision_tree_from_scratch.py`](from_scratch/decision_tree_from_scratch.py) | Gini impurity, exhaustive search over every feature and threshold, depth 5 |
| [`logistic_regression_from_scratch.py`](from_scratch/logistic_regression_from_scratch.py) | Sigmoid, log-loss + L2, Newton's method (12 steps) |
| [`gradient_boosting_from_scratch.py`](from_scratch/gradient_boosting_from_scratch.py) | Feature binning, histogram split search with gain $G_L^2/H_L + G_R^2/H_R - G^2/H$, best-first tree growth (31 leaves), Newton leaf values, 100 boosting rounds with learning rate 0.1 |
| [`compare_with_sklearn.py`](from_scratch/compare_with_sklearn.py) | Runs both and compares them with scikit-learn |
| [`data_prep.py`](from_scratch/data_prep.py) | The same cleaning, time split, label and 34 features as the notebook |

| Test set (Sep–Nov) | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| kNN from scratch (k=31) | 0.8307 | 0.9085 | 0.6515 | 0.7588 | 0.9464 |
| kNN scikit-learn | 0.8307 | 0.9085 | 0.6515 | 0.7588 | 0.9464 |
| Gradient boosting from scratch | 0.8327 | 0.9034 | 0.6616 | 0.7638 | 0.9321 |
| Gradient boosting scikit-learn | 0.8327 | 0.9034 | 0.6616 | 0.7638 | 0.9321 |
| Decision tree from scratch (depth 5) | 0.7212 | 0.7800 | 0.4432 | 0.5652 | 0.8003 |
| Decision tree scikit-learn | 0.7212 | 0.7800 | 0.4432 | 0.5652 | 0.8003 |
| Logistic regression from scratch | 0.7537 | 0.9339 | 0.4280 | 0.5870 | 0.9272 |
| Logistic regression scikit-learn | 0.7537 | 0.9339 | 0.4280 | 0.5870 | 0.9274 |

```bash
python from_scratch/compare_with_sklearn.py        # from the repository root
```

## Repository structure

```
analysis.ipynb          Full analysis: cleaning, EDA, time split, models, evaluation, figures
data/
  SeoulBikeData_raw.csv             Original dataset (UCI #560)
  SeoulBikeData_clean_labelled.csv  Cleaned data with train/test split and the high-demand label
figures/                Charts produced by the notebook
results.json            Every number used in the slides/report (written by the notebook)

export_model.py         Retrains the final model on all 12 months and exports its trees to model.json
index.html + model.json The web app (pure JavaScript, no server; same predictions as scikit-learn)

model_comparison/       Extra runs behind the "why boosting, not kNN/SVM/NB" comparison
  three_models.py       Proposal comparison: gradient boosting, kNN, decision tree + confusion matrices → three_models.json
  compare.py            Test-set scores of all models    → compare.json
  cv_svm.py             SVM cross-validation + per-month AUC
  cv_gb.py              Light tuning of SVM and boosting
  perm.py               Permutation importance of boosting

from_scratch/           kNN and gradient boosting written by hand (see section above)

explainer/              Interactive page: trees, sigmoid, boosting, why not other models
  gen.py                Builds explainer/data.json from the raw data
```

## How to run

```bash
pip install -r requirements.txt

# 1. Full analysis (writes figures/ and results.json)
jupyter notebook analysis.ipynb          # or upload to Google Colab with the data/ folder

# 2. Rebuild the web-app model
python export_model.py data/SeoulBikeData_raw.csv model.json

# 3. Model comparison
python model_comparison/three_models.py     # the 3 models in the proposal, with confusion matrices
python model_comparison/compare.py data/SeoulBikeData_raw.csv model_comparison/compare.json
python model_comparison/cv_svm.py  data/SeoulBikeData_raw.csv model_comparison/compare.py
python model_comparison/cv_gb.py   data/SeoulBikeData_raw.csv model_comparison/compare.py
python model_comparison/perm.py    data/SeoulBikeData_raw.csv model_comparison/compare.py

# 4. Run the app / explainer locally
python -m http.server 8000               # open http://localhost:8000 and /explainer/
```

Reproducibility, checked on scikit-learn 1.9:
- `export_model.py` regenerates a byte-identical `model.json`, and its JavaScript predictions match scikit-learn exactly (max difference 0.0).
- `compare.py` reproduces every score above.
- The notebook reproduces `results.json`, apart from differences in the 4th decimal place caused by the library version.

## Method in short

- **Data:** 8,760 hourly records from Dec 2017 to Nov 2018. Removing hours when the system was not running leaves 8,465 (6,528 for training, 1,937 for testing).
- **Split by time:** train on Dec–Aug, test on Sep–Nov. There is no random shuffling, so no information leaks from the future into training.
- **Label:** "high" means the count is above 997, a threshold taken from the training data only.
- **Features:** 34 in total. Ten are temperature, humidity, wind, visibility, dew point, solar radiation, rain, snow, holiday and weekend; the other 24 are the hour of the day, one-hot encoded.
- **Model:** `HistGradientBoostingClassifier`, checked with `TimeSeriesSplit` cross-validation. The decision cut-off is chosen by misclassification cost.

## Data source

Seoul Bike Sharing Demand, UCI Machine Learning Repository #560. Sathishkumar V E, Jangwoo Park & Yongyun Cho (2020), *Using data mining techniques for bike sharing demand prediction in metropolitan city*, Computer Communications 153, 353–366.

## AI-use declaration

Built with help from an AI assistant (Claude), used for code, the web app and the explanations. The analysis decisions, results and their interpretation were checked and are presented by the student.
