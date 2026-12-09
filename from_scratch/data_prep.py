"""Data preparation, the same as in analysis.ipynb.

Steps:
1. Load the Seoul bike data (8,760 hourly rows).
2. Keep only hours when the rental system was working (8,465 rows).
3. Split by TIME: train = Dec 2017 to Aug 2018, test = Sep to Nov 2018.
4. Label: "high demand" = count above the 75th percentile of TRAINING counts (997.25 bikes).
5. Features (34): 10 numeric/binary columns + the hour of the day one-hot encoded (24 columns).
"""
import numpy as np
import pandas as pd

NUMERIC = ["temp", "humidity", "wind", "visibility", "dew_point", "solar", "rain", "snow", "holiday", "weekend"]


def load(path="data/SeoulBikeData_raw.csv"):
    raw = pd.read_csv(path, encoding="latin1")
    raw.columns = ["date", "count", "hour", "temp", "humidity", "wind", "visibility", "dew_point",
                   "solar", "rain", "snow", "season", "holiday", "functioning_day"]
    raw["date"] = pd.to_datetime(raw["date"], dayfirst=True)

    df = raw[raw.functioning_day == "Yes"].copy().reset_index(drop=True)
    df["weekend"] = (df.date.dt.dayofweek >= 5).astype(int)
    df["holiday"] = (df.holiday == "Holiday").astype(int)

    split = pd.Timestamp("2018-09-01")
    is_train = (df.date < split).values

    threshold = float(df.loc[is_train, "count"].quantile(0.75))   # from training data only -> no leakage
    y = (df["count"] > threshold).astype(int).values

    hours = pd.get_dummies(df.hour, prefix="h").reindex(columns=[f"h_{i}" for i in range(24)], fill_value=0).astype(int)
    X = pd.concat([df[NUMERIC], hours], axis=1)
    feature_names = list(X.columns)
    X = X.values.astype(float)

    return X[is_train], y[is_train], X[~is_train], y[~is_train], feature_names, threshold
