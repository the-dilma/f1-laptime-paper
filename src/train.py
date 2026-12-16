"""
train.py - train and compare the four models on data/laps_model.csv.

Models
  1. Naive baseline      next lap = previous lap
  2. Linear regression
  3. Random forest
  4. XGBoost
  (+ ablation: XGBoost without the previous-lap telemetry features)

Setup
  Train on all 2023 races, test on all 2024 races (an unseen season).
  Hyperparameters are tuned with 5-fold GroupKFold on 2023, grouped by race,
  so laps from one race are never in both the training and validation folds.

  The ML models predict the CHANGE from the previous lap
  (LapTime - PrevLapTime) and the prediction is added back to PrevLapTime.
  All metrics are reported on the lap time itself, in seconds.
  (Tree models predict step-wise values, so learning the small lap-to-lap
  change works much better than learning 68-115 s lap times across circuits.)

Outputs (folder results/ and figures/)
  results/results_table.csv     Table III: MAE, RMSE, R2 per model
  results/best_params.json      tuned hyperparameters (for Section III-D)
  results/error_by_compound.csv / error_by_circuit.csv
  results/test_predictions.csv
  figures/fig_shap.png          SHAP summary for XGBoost (Fig. 1)
  figures/fig_error_compound.png  MAE by compound (Fig. 2)

How to run (from the project folder, with (venv) active):
  python src/train.py
Takes roughly 5-20 minutes, mostly for tuning random forest and XGBoost.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor
import shap

SEED = 42
N_ITER_RF = 10     # random-search tries for random forest
N_ITER_XGB = 20    # random-search tries for XGBoost

# Which feature set to use:  python src/train.py relative   (default)
#                             python src/train.py absolute   (first version)
FEATURE_SET = sys.argv[1] if len(sys.argv) > 1 else "relative"
RES = os.path.join("results", FEATURE_SET)
FIGS = os.path.join("figures", FEATURE_SET)
os.makedirs(RES, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)

df = pd.read_csv(os.path.join("data", "laps_model.csv"))
TARGET = "LapTime_s"
CAT = ["Compound"]
if FEATURE_SET == "absolute":
    # raw values: these also tell the model WHICH circuit/race it is
    TEL = [c for c in df.columns if c.startswith("prev_tel_")]
    NUM = ["LapNumber", "LapsRemaining", "RaceProgress", "TyreLife", "Stint", "FreshTyre",
           "PrevLapTime", "Prev3CleanMean", "PrevLapPctOfQuali", "QualiBest_s",
           "TrackTemp", "AirTemp", "Humidity"] + TEL
else:
    # within-race relative values: mean the same thing at every circuit
    TEL = [c for c in df.columns if c.startswith("prev_rel_tel_")]
    NUM = ["LapNumber", "RaceProgress", "TyreLife", "Stint", "FreshTyre",
           "PrevVsPrev3", "TrackTempChange"] + TEL
print(f"Feature set: {FEATURE_SET} ({len(NUM) + len(CAT)} features)")

train = df[df["Year"] == 2023].reset_index(drop=True)
test = df[df["Year"] == 2024].reset_index(drop=True)
y_train_delta = train[TARGET] - train["PrevLapTime"]
groups = train["RaceID"]
cv = GroupKFold(n_splits=5)
print(f"Train: {len(train)} laps ({train['RaceID'].nunique()} races, 2023) | "
      f"Test: {len(test)} laps ({test['RaceID'].nunique()} races, 2024)")


def preprocessor(num, scale):
    num_step = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("num", num_step, num),
        ("cat", OneHotEncoder(categories=[["SOFT", "MEDIUM", "HARD"]],
                              handle_unknown="ignore"), CAT),
    ])


def metrics(name, y_true, y_pred, prev, fit_s):
    return {
        "Model": name,
        "MAE (s)": mean_absolute_error(y_true, y_pred),
        "RMSE (s)": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2 (lap time)": r2_score(y_true, y_pred),
        "R2 (lap-time change)": r2_score(y_true - prev, y_pred - prev),
        "Train time (s)": fit_s,
    }


results, preds, best_params = [], {}, {}
y_test, prev_test = test[TARGET], test["PrevLapTime"]

# ---------------------------------------------------------------- 1. naive
preds["Naive baseline"] = prev_test.values
results.append(metrics("Naive baseline", y_test, prev_test, prev_test, 0.0))
p = test["Prev3CleanMean"]
preds["Mean of last 3 laps"] = p.values
results.append(metrics("Mean of last 3 laps", y_test, p, prev_test, 0.0))

# ---------------------------------------------------------------- 2. linear
t0 = time.time()
lr = Pipeline([("prep", preprocessor(NUM, scale=True)), ("model", LinearRegression())])
lr.fit(train[NUM + CAT], y_train_delta)
fit_s = time.time() - t0
p = prev_test + lr.predict(test[NUM + CAT])
preds["Linear regression"] = p.values
results.append(metrics("Linear regression", y_test, p, prev_test, fit_s))
print("Linear regression done")

# ---------------------------------------------------------------- 3. random forest
rf = Pipeline([("prep", preprocessor(NUM, scale=False)),
               ("model", RandomForestRegressor(random_state=SEED, n_jobs=-1))])
rf_grid = {
    "model__n_estimators": [200, 400],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_leaf": [1, 5, 20],
    "model__max_features": [0.33, 0.5, 1.0],
}
t0 = time.time()
rf_search = RandomizedSearchCV(rf, rf_grid, n_iter=N_ITER_RF, cv=cv,
                               scoring="neg_mean_absolute_error",
                               random_state=SEED, n_jobs=1, verbose=1)
rf_search.fit(train[NUM + CAT], y_train_delta, groups=groups)
tune_rf = time.time() - t0
best_params["Random forest"] = {k.replace("model__", ""): v for k, v in rf_search.best_params_.items()}
cv_mae = {"Random forest": -rf_search.best_score_}
t0 = time.time()
rf_best = rf_search.best_estimator_.fit(train[NUM + CAT], y_train_delta)
fit_s = time.time() - t0
p = prev_test + rf_best.predict(test[NUM + CAT])
preds["Random forest"] = p.values
results.append(metrics("Random forest", y_test, p, prev_test, fit_s))
print(f"Random forest done (tuning {tune_rf:.0f} s)")

# ---------------------------------------------------------------- 4. XGBoost
xgb_grid = {
    "model__n_estimators": [300, 600, 1000],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__max_depth": [3, 5, 7],
    "model__subsample": [0.7, 0.9, 1.0],
    "model__colsample_bytree": [0.7, 0.9, 1.0],
    "model__min_child_weight": [1, 5, 10],
}


def make_xgb(num):
    return Pipeline([("prep", preprocessor(num, scale=False)),
                     ("model", XGBRegressor(objective="reg:squarederror", tree_method="hist",
                                            random_state=SEED, n_jobs=-1))])


t0 = time.time()
xgb_search = RandomizedSearchCV(make_xgb(NUM), xgb_grid, n_iter=N_ITER_XGB, cv=cv,
                                scoring="neg_mean_absolute_error",
                                random_state=SEED, n_jobs=1, verbose=1)
xgb_search.fit(train[NUM + CAT], y_train_delta, groups=groups)
tune_xgb = time.time() - t0
best_params["XGBoost"] = {k.replace("model__", ""): v for k, v in xgb_search.best_params_.items()}
cv_mae["XGBoost"] = -xgb_search.best_score_
t0 = time.time()
xgb_best = xgb_search.best_estimator_.fit(train[NUM + CAT], y_train_delta)
fit_s = time.time() - t0
p = prev_test + xgb_best.predict(test[NUM + CAT])
preds["XGBoost"] = p.values
results.append(metrics("XGBoost", y_test, p, prev_test, fit_s))
print(f"XGBoost done (tuning {tune_xgb:.0f} s)")

# ---------------------------------------------------------------- 5. ablation
NUM_NO_TEL = [c for c in NUM if c not in TEL]
abl = make_xgb(NUM_NO_TEL).set_params(**xgb_search.best_params_)
t0 = time.time()
abl.fit(train[NUM_NO_TEL + CAT], y_train_delta)
fit_s = time.time() - t0
p = prev_test + abl.predict(test[NUM_NO_TEL + CAT])
preds["XGBoost without telemetry"] = p.values
results.append(metrics("XGBoost without telemetry", y_test, p, prev_test, fit_s))

# ---------------------------------------------------------------- results table
res = pd.DataFrame(results)
naive_mae = res.loc[res["Model"] == "Naive baseline", "MAE (s)"].item()
res["MAE vs naive (%)"] = (naive_mae - res["MAE (s)"]) / naive_mae * 100
res = res.round(4)
res.to_csv(os.path.join(RES, "results_table.csv"), index=False)
json.dump(best_params, open(os.path.join(RES, "best_params.json"), "w"), indent=2,
          default=lambda o: o.item() if hasattr(o, "item") else str(o))

out = test[["RaceID", "EventName", "Driver", "LapNumber", "Compound", "TyreLife", TARGET]].copy()
for k, v in preds.items():
    out["pred_" + k.replace(" ", "_")] = v
out.to_csv(os.path.join(RES, "test_predictions.csv"), index=False)

# ---------------------------------------------------------------- error analysis
main_models = ["Naive baseline", "Linear regression", "Random forest", "XGBoost"]
err = {m: (out[TARGET] - preds[m]).abs() for m in main_models}
by_comp = pd.DataFrame({m: e.groupby(out["Compound"]).mean() for m, e in err.items()})
by_comp["laps"] = out["Compound"].value_counts()
by_comp = by_comp.reindex(["SOFT", "MEDIUM", "HARD"]).round(4)
by_comp.to_csv(os.path.join(RES, "error_by_compound.csv"))
by_circ = pd.DataFrame({m: e.groupby(out["EventName"]).mean() for m, e in err.items()})
by_circ["laps"] = out["EventName"].value_counts()
by_circ.sort_values("XGBoost").round(4).to_csv(os.path.join(RES, "error_by_circuit.csv"))

# Fig. 2: MAE by compound
fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
x = np.arange(3)
w = 0.2
shades = ["#bdbdbd", "#9ecae1", "#4292c6", "#08519c"]
for i, m in enumerate(main_models):
    ax.bar(x + (i - 1.5) * w, by_comp[m].values, w, label=m, color=shades[i])
ax.set_xticks(x, ["Soft", "Medium", "Hard"], fontsize=7)
ax.set_ylabel("MAE (s)", fontsize=8)
ax.tick_params(labelsize=7)
ax.legend(fontsize=6, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.grid(axis="y", alpha=0.3, lw=0.5)
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_error_compound.png"))
plt.close(fig)

# ---------------------------------------------------------------- SHAP (Fig. 1)
prep = xgb_best.named_steps["prep"]
model = xgb_best.named_steps["model"]
sample = test.sample(n=min(2000, len(test)), random_state=SEED)
X_s = prep.transform(sample[NUM + CAT])
names = NUM + [f"Compound={c}" for c in ["SOFT", "MEDIUM", "HARD"]]
X_s = pd.DataFrame(np.asarray(X_s, dtype=float), columns=names)
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(X_s)
plt.figure()
shap.summary_plot(sv, X_s, max_display=12, show=False, plot_size=(5, 4))
plt.xlabel("SHAP value (effect on predicted lap-time change, s)", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIGS, "fig_shap.png"), dpi=300)
plt.close()
imp = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
imp.round(5).to_csv(os.path.join(RES, "shap_importance.csv"), header=["mean_abs_shap"])

# ---------------------------------------------------------------- print summary
pd.set_option("display.width", 200)
print("\n=== TABLE III: performance on the 2024 test season ===")
print(res.to_string(index=False))
print("\n=== MAE by compound (s) ===")
print(by_comp.to_string())
print("\n=== Top SHAP features (XGBoost) ===")
print(imp.head(8).round(4).to_string())
print("\n=== Cross-validation MAE on 2023 (tuning) ===")
print(f"Naive baseline (2023): {(train[TARGET] - train['PrevLapTime']).abs().mean():.4f}")
for k, v in cv_mae.items():
    print(f"{k} (best CV): {v:.4f}")
print("\n=== Best hyperparameters ===")
print(json.dumps(best_params, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print(f"\nSaved {RES}/ and {FIGS}/.")
