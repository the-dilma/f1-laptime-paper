# F1 Lap-Time Prediction with Machine Learning

Code for the paper **"Relative Features Matter: A Comparative Study of Machine Learning Models for Formula 1 Lap-Time Prediction Using Telemetry Data"** (in preparation for SCSE 2027).

The project predicts a driver's **next race lap time** from information available before the lap starts, and compares linear regression, random forest and XGBoost against a naive "same as the previous lap" baseline. Models are trained on the 2023 season and tested on the unseen 2024 season.

## Main results (2024 test season, relative features)

| Model | MAE (s) | vs naive | Races won (of 20) |
|---|---|---|---|
| Naive baseline | 0.388 | – | – |
| Linear regression | 0.382 | +1.6% | 14 |
| **Random forest** | **0.357** | **+7.9%** | **20** |
| XGBoost | 0.360 | +7.2% | 19 |

With absolute features (raw lap times, temperatures, humidity), all three models were **worse** than the naive baseline, because those values let the models memorise individual training races. Describing each lap relative to the driver's earlier laps in the same race fixed this.

## Scripts (in `src/`), in the order they are run

| Script | What it does | Output |
|---|---|---|
| `test_data.py` | Quick check that FastF1 and the F1 login work (loads one race) | printed table |
| `collect.py` | Downloads every race and qualifying session of 2023 and 2024 with FastF1; one row per lap with timing, tyre, weather and a telemetry summary | `data/raw/`, `data/laps_raw.csv` |
| `features.py` | Removes non-representative laps (Table I) and builds the absolute and relative features | `data/laps_model.csv`, `data/cleaning_table.csv`, `data/dataset_summary.txt` |
| `train.py` | Trains and tunes the models (GroupKFold by race on 2023), tests on 2024, SHAP analysis, telemetry ablation | `results/<set>/`, `figures/<set>/` |
| `stats.py` | Per-race MAE and Wilcoxon signed-rank tests; per-race figure (Fig. 1) | `results/relative/per_race_stats.txt`, `figures/relative/fig_per_race.png` |
| `cv_baselines.py` | Cross-validation MAE for the naive baseline and linear regression (Table IV) | `results/cv_baselines.csv` |
| `make_importance_fig.py` | Feature-importance chart with readable names (Fig. 2) | `figures/relative/fig_importance.png` |

## How to run

```
python -m venv venv
venv\Scripts\activate          (Windows)   |   source venv/bin/activate   (Mac/Linux)
python -m pip install fastf1 pandas scikit-learn xgboost shap matplotlib scipy

python src/collect.py          # 1-3 h; pauses automatically for FastF1's hourly request limit
python src/features.py
python src/train.py            # relative features (main results)
python src/train.py absolute   # absolute features (comparison)
python src/stats.py
python src/cv_baselines.py
python src/make_importance_fig.py
```

All experiments use a fixed random seed (42).

## Data

The data are **not included** in this repository. They come from the official Formula 1 timing service through the [FastF1](https://github.com/theOehrly/Fast-F1) library (v3.10.0). Since late 2026, FastF1 needs a Formula 1 account with an F1 TV subscription to download them; `collect.py` asks for the login on first run. Running the scripts above recreates every file in `data/`.

Only the summary files `data/cleaning_table.csv` and `data/dataset_summary.txt` are included.
