"""
collect.py - download every race lap of the 2023 and 2024 F1 seasons with FastF1.

What it saves
  data/raw/<year>_<round>.csv   one file per race (so a crash never loses finished races)
  data/laps_raw.csv             all races joined together (written at the end)
  data/collect_log.txt          which races worked or failed

One row = one lap of one driver. Nothing is filtered or cleaned here;
cleaning and feature building happen in the next script (features.py).

How to run (from the project folder, with (venv) active):
  python src/collect.py

It is safe to stop it (Ctrl+C) and run it again: races that are already
saved in data/raw/ are skipped.
"""

import os
import time
import warnings

import numpy as np
import pandas as pd
import fastf1
from fastf1.exceptions import RateLimitExceededError

# ---------------------------------------------------------------- settings
WAIT_MIN = 61        # minutes to pause when FastF1's hourly request limit is reached
RACES_PER_HOUR = 20  # each race (+ its qualifying) uses about 20-25 requests of the 500/hour
SEASONS = [2023, 2024]
CACHE_DIR = "f1_cache"
RAW_DIR = os.path.join("data", "raw")
OUT_FILE = os.path.join("data", "laps_raw.csv")
LOG_FILE = os.path.join("data", "collect_log.txt")

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RAW_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=FutureWarning)
fastf1.Cache.configure(cache_dir=CACHE_DIR)
fastf1.set_log_level("WARNING")  # hide the long INFO messages


def log(msg):
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {msg}\n")


def seconds(td):
    """pandas Timedelta -> float seconds (NaN stays NaN)."""
    return td.dt.total_seconds()


def telemetry_summary(lap):
    """Summarise the car telemetry of ONE lap into a few numbers.
    These are later shifted by one lap in features.py, so the model
    only ever sees the telemetry of the PREVIOUS lap (no leakage)."""
    try:
        car = lap.get_car_data()
        if car is None or len(car) < 10:
            raise ValueError("too few samples")
        return {
            "tel_speed_mean": car["Speed"].mean(),
            "tel_speed_max": car["Speed"].max(),
            "tel_rpm_mean": car["RPM"].mean(),
            "tel_full_throttle_pct": (car["Throttle"] >= 99).mean() * 100,
            "tel_brake_pct": car["Brake"].astype(bool).mean() * 100,
            "tel_gear_changes": int((car["nGear"].diff().fillna(0) != 0).sum()),
            "tel_drs_open_pct": (car["DRS"] >= 10).mean() * 100,
            "tel_samples": len(car),
        }
    except Exception:
        return {k: np.nan for k in [
            "tel_speed_mean", "tel_speed_max", "tel_rpm_mean",
            "tel_full_throttle_pct", "tel_brake_pct", "tel_gear_changes",
            "tel_drs_open_pct", "tel_samples"]}


def quali_best_laps(year, rnd):
    """Each driver's fastest qualifying lap (seconds) at this event."""
    try:
        q = fastf1.get_session(year, rnd, "Q")
        q.load(laps=True, telemetry=False, weather=False, messages=False)
        best = q.laps.groupby("Driver")["LapTime"].min()
        return best.dt.total_seconds().rename("QualiBest_s")
    except RateLimitExceededError:
        raise
    except Exception as e:
        log(f"   (no qualifying times: {e})")
        return pd.Series(dtype=float, name="QualiBest_s")


def collect_race(year, rnd, event_name, location):
    race = fastf1.get_session(year, rnd, "R")
    race.load(laps=True, telemetry=True, weather=True, messages=True)
    laps = race.laps.reset_index(drop=True)

    df = pd.DataFrame({
        "Year": year,
        "Round": rnd,
        "EventName": event_name,
        "Circuit": location,
        "Driver": laps["Driver"],
        "Team": laps["Team"],
        "LapNumber": laps["LapNumber"],
        "LapTime_s": seconds(laps["LapTime"]),
        "Sector1_s": seconds(laps["Sector1Time"]),   # NOT for features (same-lap)
        "Sector2_s": seconds(laps["Sector2Time"]),
        "Sector3_s": seconds(laps["Sector3Time"]),
        "Stint": laps["Stint"],
        "Compound": laps["Compound"],
        "TyreLife": laps["TyreLife"],
        "FreshTyre": laps["FreshTyre"],
        "TrackStatus": laps["TrackStatus"].astype(str),
        "IsAccurate": laps["IsAccurate"],
        "Deleted": laps["Deleted"],
        "Position": laps["Position"],
        "PitIn": laps["PitInTime"].notna(),
        "PitOut": laps["PitOutTime"].notna(),
        "LapStartTime_s": seconds(laps["LapStartTime"]),
    })
    df["TotalRaceLaps"] = int(laps["LapNumber"].max())

    # weather at the time of each lap (one row per lap, same order)
    try:
        w = laps.get_weather_data().reset_index(drop=True)
        for col in ["AirTemp", "TrackTemp", "Humidity", "Pressure", "Rainfall", "WindSpeed"]:
            df[col] = w[col].values
    except Exception as e:
        log(f"   (no weather data: {e})")

    # telemetry summary per lap
    tel_rows = [telemetry_summary(lap) for _, lap in laps.iterlaps()]
    df = pd.concat([df, pd.DataFrame(tel_rows)], axis=1)

    # driver/car pace from qualifying
    df = df.merge(quali_best_laps(year, rnd), how="left",
                  left_on="Driver", right_index=True)
    return df


def main():
    log("=== collection started ===")
    fresh = 0  # races downloaded in this run
    for year in SEASONS:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, ev in schedule.iterrows():
            rnd = int(ev["RoundNumber"])
            out = os.path.join(RAW_DIR, f"{year}_{rnd:02d}.csv")
            if os.path.exists(out):
                log(f"{year} R{rnd:02d} {ev['EventName']}: already saved, skipping")
                continue
            if fresh and fresh % RACES_PER_HOUR == 0:
                log(f"   {fresh} races downloaded - pausing {WAIT_MIN} min to stay under "
                    f"the hourly limit (resumes about "
                    f"{time.strftime('%H:%M', time.localtime(time.time() + WAIT_MIN * 60))})")
                time.sleep(WAIT_MIN * 60)
            fresh += 1
            for attempt in range(3):
                t0 = time.time()
                log(f"{year} R{rnd:02d} {ev['EventName']}: loading...")
                try:
                    df = collect_race(year, rnd, ev["EventName"], ev["Location"])
                    df.to_csv(out, index=False)
                    log(f"   saved {len(df)} laps in {time.time() - t0:.0f} s")
                    break
                except RateLimitExceededError:
                    # FastF1 allows 500 requests per hour. Wait, then retry this race.
                    log(f"   hourly request limit reached - pausing {WAIT_MIN} min "
                        f"(resumes about {time.strftime('%H:%M', time.localtime(time.time() + WAIT_MIN * 60))})")
                    time.sleep(WAIT_MIN * 60)
                except Exception as e:
                    log(f"   FAILED: {type(e).__name__}: {e}")
                    break

    files = sorted(f for f in os.listdir(RAW_DIR) if f.endswith(".csv"))
    if files:
        all_laps = pd.concat([pd.read_csv(os.path.join(RAW_DIR, f)) for f in files],
                             ignore_index=True)
        all_laps.to_csv(OUT_FILE, index=False)
        log(f"=== done: {len(files)} races, {len(all_laps)} laps -> {OUT_FILE} ===")
    else:
        log("=== no races saved ===")


if __name__ == "__main__":
    main()
