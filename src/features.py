"""
features.py - clean data/laps_raw.csv and build the model features.

Input
  data/laps_raw.csv          (made by collect.py)
Output
  data/laps_model.csv        clean laps + features + target, ready for train.py
  data/cleaning_table.csv    laps removed by each filter (Table I in the paper)
  data/dataset_summary.txt   counts for the Data section of the paper
  figures/fig_tyre_age.png   exploratory figure: pace vs tyre age by compound

Rule used everywhere: a feature for lap n may only use information known
BEFORE lap n starts (previous laps, tyre state, qualifying, weather).

How to run (from the project folder, with (venv) active):
  python src/features.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = os.path.join("data", "laps_raw.csv")
OUT = os.path.join("data", "laps_model.csv")
TABLE = os.path.join("data", "cleaning_table.csv")
SUMMARY = os.path.join("data", "dataset_summary.txt")
FIG = os.path.join("figures", "fig_tyre_age.png")
OUTLIER_PCT = 7.0          # laps > 7% slower than the driver's median in that race
DRY = ["SOFT", "MEDIUM", "HARD"]
os.makedirs("figures", exist_ok=True)

TEL = ["tel_speed_mean", "tel_speed_max", "tel_rpm_mean", "tel_full_throttle_pct",
       "tel_brake_pct", "tel_gear_changes", "tel_drs_open_pct"]

# ------------------------------------------------------------------ load
df = pd.read_csv(RAW, dtype={"TrackStatus": str})
df["TrackStatus"] = df["TrackStatus"].str.replace(r"\.0$", "", regex=True)
for col in ["PitIn", "PitOut", "IsAccurate", "Deleted", "FreshTyre", "Rainfall"]:
    if col in df.columns:
        df[col] = df[col].astype(str).str.lower().isin(["true", "1", "1.0"])
df["RaceID"] = df["Year"].astype(str) + "_" + df["Round"].astype(int).map("{:02d}".format)
df = df.sort_values(["RaceID", "Driver", "LapNumber"]).reset_index(drop=True)
g = df.groupby(["RaceID", "Driver"], sort=False)

raw_counts = {
    "races": df["RaceID"].nunique(),
    "drivers": df["Driver"].nunique(),
    "laps": len(df),
}

# ------------------------------------------------- which laps are "clean"?
# Each rule is applied in order; the table counts laps removed by each.
wet_race = df.groupby("RaceID").apply(
    lambda r: (~r["Compound"].isin(DRY) & r["Compound"].notna()).any()
    or r.get("Rainfall", pd.Series(False)).any(),
    include_groups=False)
wet_ids = sorted(wet_race[wet_race].index)

rules = [
    ("First lap of race",                   df["LapNumber"] == 1),
    ("No lap time recorded",                df["LapTime_s"].isna()),
    ("Pit-entry or pit-exit lap",           df["PitIn"] | df["PitOut"]),
    ("Safety car, VSC or yellow flag",      df["TrackStatus"] != "1"),
    ("Inaccurate timing (FastF1 flag)",     ~df["IsAccurate"]),
    ("Deleted lap (track limits)",          df["Deleted"]),
    ("Wet race (inters/wets or rainfall)",  df["RaceID"].isin(wet_ids)),
    ("Non-dry tyre compound",               ~df["Compound"].isin(DRY)),
]
clean = pd.Series(True, index=df.index)
removed = []
for name, bad in rules:
    hit = clean & bad.fillna(False)
    removed.append((name, int(hit.sum())))
    clean &= ~hit

# outliers: compared with the driver's median CLEAN lap in that race
med = df["LapTime_s"].where(clean).groupby([df["RaceID"], df["Driver"]]).transform("median")
bad = df["LapTime_s"] > med * (1 + OUTLIER_PCT / 100)
hit = clean & bad.fillna(False)
removed.append((f"Outlier (> {OUTLIER_PCT:.0f}% slower than driver median)", int(hit.sum())))
clean &= ~hit
df["IsClean"] = clean

# --------------------------------------------------------------- features
# All lag features come from earlier laps of the SAME driver in the SAME race.
df["PrevLapTime"] = g["LapTime_s"].shift(1)
df["PrevLapClean"] = g["IsClean"].shift(1).fillna(False).astype(bool)
clean_time = df["LapTime_s"].where(df["IsClean"])
df["Prev3CleanMean"] = (clean_time.groupby([df["RaceID"], df["Driver"]])
                        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()))
for c in TEL:
    df["prev_" + c] = g[c].shift(1)

# --- relative (within-race) features: the same at every circuit -------------
# change of the previous lap against the driver's recent clean laps
df["PrevVsPrev3"] = df["PrevLapTime"] - df["Prev3CleanMean"]
# previous-lap telemetry minus the mean of the 3 clean laps before it
for c in TEL:
    clean_tel = df[c].where(df["IsClean"])
    earlier = (clean_tel.groupby([df["RaceID"], df["Driver"]])
               .transform(lambda s: s.shift(2).rolling(3, min_periods=1).mean()))
    df["prev_rel_" + c] = (df["prev_" + c] - earlier).fillna(0.0)
# how much the track has warmed up or cooled down since the start of the race
df["TrackTempChange"] = df["TrackTemp"] - g["TrackTemp"].transform("first")

df["LapsRemaining"] = df["TotalRaceLaps"] - df["LapNumber"]
df["RaceProgress"] = df["LapNumber"] / df["TotalRaceLaps"]
df["PrevLapPctOfQuali"] = df["PrevLapTime"] / df["QualiBest_s"] * 100

FEATURES = (["LapNumber", "LapsRemaining", "RaceProgress",
             "Compound", "TyreLife", "Stint", "FreshTyre",
             "PrevLapTime", "Prev3CleanMean", "PrevLapPctOfQuali",
             "QualiBest_s", "TrackTemp", "AirTemp", "Humidity"]
            + ["prev_" + c for c in TEL])
TARGET = "LapTime_s"
KEYS = ["Year", "Round", "RaceID", "EventName", "Circuit", "Driver", "Team"]

# final two filters: previous lap must be clean, and no missing feature values
m = df["IsClean"]
hit = m & ~df["PrevLapClean"]
removed.append(("Previous lap not clean (lag features unreliable)", int(hit.sum())))
m &= ~hit
missing = df[[f for f in FEATURES if f != "Compound"]].isna().any(axis=1)
hit = m & missing
removed.append(("Missing feature value (telemetry, weather or qualifying)", int(hit.sum())))
m &= ~hit

EXTRA = ["PrevVsPrev3", "TrackTempChange"] + ["prev_rel_" + c for c in TEL]
model = df.loc[m, KEYS + FEATURES + EXTRA + [TARGET]].reset_index(drop=True)
model["FreshTyre"] = model["FreshTyre"].astype(int)
model.to_csv(OUT, index=False)

# --------------------------------------------------------------- reports
table = pd.DataFrame(removed, columns=["Filter", "Laps removed"])
table.loc[len(table)] = ["Laps remaining", len(model)]
table.to_csv(TABLE, index=False)

lines = [
    "DATASET SUMMARY (for Section III-A and Table I)",
    f"Raw data: {raw_counts['races']} races, {raw_counts['drivers']} drivers, {raw_counts['laps']} laps",
    f"Wet races removed ({len(wet_ids)}): {', '.join(wet_ids) if wet_ids else 'none'}",
    "",
    table.to_string(index=False),
    "",
    f"Final dataset: {len(model)} laps, {model['RaceID'].nunique()} races, {model['Driver'].nunique()} drivers",
    f"  2023 (train): {int((model['Year'] == 2023).sum())} laps, {model.loc[model['Year'] == 2023, 'RaceID'].nunique()} races",
    f"  2024 (test):  {int((model['Year'] == 2024).sum())} laps, {model.loc[model['Year'] == 2024, 'RaceID'].nunique()} races",
    "",
    "Laps per compound:",
    model["Compound"].value_counts().to_string(),
    "",
    "Lap time (s): " + model[TARGET].describe().round(3).to_string().replace("\n", " | "),
    "",
    f"Absolute features ({len(FEATURES)}): " + ", ".join(FEATURES),
    f"Relative features added ({len(EXTRA)}): " + ", ".join(EXTRA),
]
open(SUMMARY, "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines))

# --------------------------------------------- exploratory figure (Fig. for III)
# Lap time as % of the driver's qualifying best, median per tyre age.
pct = model[TARGET] / model["QualiBest_s"] * 100
colors = {"SOFT": "#d62728", "MEDIUM": "#e6b800", "HARD": "#7f7f7f"}
fig, ax = plt.subplots(figsize=(3.5, 2.4), dpi=300)
for comp in DRY:
    sel = model["Compound"] == comp
    s = pct[sel].groupby(model.loc[sel, "TyreLife"]).agg(["median", "size"])
    s = s[(s.index <= 40) & (s["size"] >= 30)]
    ax.plot(s.index, s["median"], label=comp.title(), color=colors[comp], lw=1.2)
ax.set_xlabel("Tyre age (laps)", fontsize=8)
ax.set_ylabel("Lap time (% of quali best)", fontsize=8)
ax.tick_params(labelsize=7)
ax.legend(fontsize=7, frameon=False)
ax.grid(alpha=0.3, lw=0.5)
fig.tight_layout()
fig.savefig(FIG)
print(f"\nSaved: {OUT}, {TABLE}, {SUMMARY}, {FIG}")
