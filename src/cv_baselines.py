"""
cv_baselines.py - cross-validation MAE on 2023 for the naive baseline and
linear regression, using exactly the same 5 grouped folds as train.py
(GroupKFold by race), for both feature sets. Fills the gaps in Table IV.

Random forest and XGBoost CV values come from train.py (best tuned setting).

Input   data/laps_model.csv
Output  results/cv_baselines.csv  (and printed)

How to run (from the project folder, with (venv) active):
  python src/cv_baselines.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv(os.path.join("data", "laps_model.csv"))
train = df[df["Year"] == 2023].reset_index(drop=True)
y = train["LapTime_s"] - train["PrevLapTime"]      # lap-time change (same target as train.py)
groups = train["RaceID"]
CAT = ["Compound"]

FEATURE_SETS = {
    "absolute": ["LapNumber", "LapsRemaining", "RaceProgress", "TyreLife", "Stint", "FreshTyre",
                 "PrevLapTime", "Prev3CleanMean", "PrevLapPctOfQuali", "QualiBest_s",
                 "TrackTemp", "AirTemp", "Humidity"]
                + [c for c in df.columns if c.startswith("prev_tel_")],
    "relative": ["LapNumber", "RaceProgress", "TyreLife", "Stint", "FreshTyre",
                 "PrevVsPrev3", "TrackTempChange"]
                + [c for c in df.columns if c.startswith("prev_rel_tel_")],
}

folds = list(GroupKFold(n_splits=5).split(train, y, groups))
rows = []
for name, num in FEATURE_SETS.items():
    naive, lr = [], []
    for tr, va in folds:
        # naive baseline: predicted change = 0, so its error is |change|
        naive.append(y.iloc[va].abs().mean())
        model = Pipeline([
            ("prep", ColumnTransformer([
                ("num", StandardScaler(), num),
                ("cat", OneHotEncoder(categories=[["SOFT", "MEDIUM", "HARD"]],
                                      handle_unknown="ignore"), CAT)])),
            ("model", LinearRegression())])
        model.fit(train.loc[tr, num + CAT], y.iloc[tr])
        lr.append(np.abs(y.iloc[va] - model.predict(train.loc[va, num + CAT])).mean())
    rows.append({"Feature set": name, "Naive baseline CV MAE": np.mean(naive),
                 "Linear regression CV MAE": np.mean(lr)})

out = pd.DataFrame(rows).round(4)
os.makedirs("results", exist_ok=True)
out.to_csv(os.path.join("results", "cv_baselines.csv"), index=False)
print("Cross-validation MAE on 2023 (5 grouped folds, same as train.py):")
print(out.to_string(index=False))
