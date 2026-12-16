import os, fastf1
os.makedirs('f1_cache', exist_ok=True)
fastf1.Cache.enable_cache('f1_cache')

s = fastf1.get_session(2024, 'Bahrain', 'R')
s.load()
laps = s.laps
print(laps.columns.tolist())
print(laps[['Driver','LapNumber','LapTime','Compound','TyreLife','TrackStatus']].head(20))