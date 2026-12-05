# Bike Demand Predictor

Live: https://ahrorbro.github.io/bike-demand-predictor/

Enter the hour, type of day and weather. The page predicts whether Seoul bike-sharing demand will be **high** (more than 997 bikes in the hour) or **normal**.

- Model: scikit-learn `HistGradientBoostingClassifier`, 34 features (hour one-hot, weather, holiday, weekend). It runs in the browser from `model.json`, and the predictions match scikit-learn exactly.
- Test on unseen months (Sep–Nov 2018): accuracy 83.3%, ROC-AUC 0.93.
- Data: Seoul Bike Sharing Demand, UCI Machine Learning Repository #560 (Sathishkumar V E, Park & Cho, 2020).
- `export_model.py` trains the model and exports it: `python export_model.py SeoulBikeData.csv model.json`

Course project by Ahrorbek Xaldaraliyev. Built with help from an AI assistant (Claude).
