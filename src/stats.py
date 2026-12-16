"""
stats.py - is the improvement over the naive baseline consistent across races?

Uses results/relative/test_predictions.csv (made by train.py).
For every 2024 test race it computes each model's MAE, counts in how many
races each model beats the naive baseline, and runs a Wilcoxon signed-rank
test on the 20 per-race MAEs (races are independent; individual laps are not).

How to run (from the project folder, with (venv) active):
  python src/stats.py            (relative feature set, default)
  python src/stats.py absolute
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

FEATURE_SET = sys.argv[1] if len(sys.argv) > 1 else "relative"
RES = os.path.join("results", FEATURE_SET)
FIGS = os.path.join("figures", FEATURE_SET)
os.makedirs(FIGS, exist_ok=True)
df = pd.read_csv(os.path.join(RES, "test_predictions.csv"))

models = {
    "Naive baseline": "pred_Naive_baseline",
    "Linear regression": "pred_Linear_regression",
    "Random forest": "pred_Random_forest",
    "XGBoost": "pred_XGBoost",
    "XGBoost without telemetry": "pred_XGBoost_without_telemetry",
}
per_race = pd.DataFrame({
    name: (df["LapTime_s"] - df[col]).abs().groupby(df["EventName"]).mean()
    for name, col in models.items()
})
per_race["laps"] = df["EventName"].value_counts()
per_race = per_race.sort_values("Random forest")
per_race.round(4).to_csv(os.path.join(RES, "per_race_mae.csv"))

lines = [f"PER-RACE ANALYSIS ({FEATURE_SET} features, {len(per_race)} test races, 2024)", ""]
base = per_race["Naive baseline"]
for name in list(models)[1:]:
    m = per_race[name]
    wins = int((m < base).sum())
    stat, p = wilcoxon(m, base, alternative="less")
    lines.append(f"{name:27s} beats naive in {wins:2d}/{len(m)} races | "
                 f"median per-race MAE {m.median():.4f} vs {base.median():.4f} | "
                 f"Wilcoxon p = {p:.4g}")
stat, p = wilcoxon(per_race["Random forest"], per_race["XGBoost"])
lines += ["", f"Random forest vs XGBoost (two-sided): p = {p:.4g}",
          "", "p < 0.05 means the difference is unlikely to be luck.",
          "", "Per-race MAE (s):", per_race.round(3).to_string()]
text = "\n".join(lines)
open(os.path.join(RES, "per_race_stats.txt"), "w", encoding="utf-8").write(text)
print(text)


# ------------------------------------------------ figure: naive vs random forest per race
pr = per_race.sort_values("Naive baseline")
names = [n.replace(" Grand Prix", "") for n in pr.index]
y = np.arange(len(pr))
fig, ax = plt.subplots(figsize=(3.5, 3.9), dpi=300)
ax.hlines(y, pr["Random forest"], pr["Naive baseline"], color="#c6dbef", lw=2, zorder=1)
ax.scatter(pr["Naive baseline"], y, s=14, color="#969696", label="Naive baseline", zorder=2)
ax.scatter(pr["Random forest"], y, s=14, color="#08519c", label="Random forest", zorder=3)
ax.set_yticks(y, names, fontsize=6.5)
ax.set_xlabel("MAE per race (s)", fontsize=8)
ax.tick_params(axis="x", labelsize=7)
ax.grid(axis="x", alpha=0.3, lw=0.5)
ax.legend(fontsize=6.5, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "fig_per_race.png"))
print(f"\nSaved {FIGS}/fig_per_race.png")
