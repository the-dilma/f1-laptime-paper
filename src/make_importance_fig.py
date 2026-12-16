"""
make_importance_fig.py - Fig. 2 of the paper: feature importance (mean |SHAP|)
with readable feature names. Reads the SHAP values that train.py saved.

Input   results/relative/shap_importance.csv   (made by train.py)
Output  figures/relative/fig_importance.png

How to run (from the project folder, with (venv) active):
  python src/make_importance_fig.py
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

IN = os.path.join("results", "relative", "shap_importance.csv")
OUT = os.path.join("figures", "relative", "fig_importance.png")
TOP = 12  # number of features to show

NAMES = {
    "PrevVsPrev3": "Prev. lap vs 3-lap mean",
    "LapNumber": "Lap number",
    "RaceProgress": "Race progress",
    "TrackTempChange": "Track temp. change",
    "TyreLife": "Tyre age",
    "Stint": "Stint number",
    "FreshTyre": "New tyre set",
    "Compound": "Tyre compound",
    "prev_rel_tel_speed_max": "Δ top speed",
    "prev_rel_tel_speed_mean": "Δ mean speed",
    "prev_rel_tel_brake_pct": "Δ braking share",
    "prev_rel_tel_full_throttle_pct": "Δ full-throttle share",
    "prev_rel_tel_rpm_mean": "Δ mean RPM",
    "prev_rel_tel_drs_open_pct": "Δ DRS-open share",
    "prev_rel_tel_gear_changes": "Δ gear changes",
}

s = pd.read_csv(IN, index_col=0)["mean_abs_shap"]
# the three Compound=... columns are one feature: add them together
comp = [i for i in s.index if i.startswith("Compound=")]
s = s.drop(comp)
s["Compound"] = pd.read_csv(IN, index_col=0)["mean_abs_shap"][comp].sum()
s = s.sort_values().tail(TOP)

is_tel = [i.startswith("prev_rel_tel") for i in s.index]
colors = ["#08519c" if t else "#9e9e9e" for t in is_tel]

fig, ax = plt.subplots(figsize=(3.5, 2.7), dpi=300)
ax.barh([NAMES.get(i, i) for i in s.index], s.values, color=colors, height=0.65)
ax.set_xlabel("Mean |SHAP value| (s)", fontsize=8)
ax.tick_params(axis="y", labelsize=6.8)
ax.tick_params(axis="x", labelsize=7)
ax.grid(axis="x", alpha=0.3, lw=0.5)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.legend(handles=[Patch(color="#08519c", label="Previous-lap telemetry (change)"),
                   Patch(color="#9e9e9e", label="Other features")],
          fontsize=6.5, frameon=False, loc="lower right")
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT)
print(f"Saved {OUT}")
