"""Download ERA5 daily weather for the South Punjab cities from Open-Meteo (free, no key)
and build the two data files the lab project uses:

    data/raw_daily.csv     36 raw daily variables per city/day
    data/model_ready.csv   raw + engineered features + next-day targets (same columns as before)

Data window: 2020-2025 (kept short to stay inside the free API quota).

Run from the project root (needs internet, ~10-15 minutes for 10 cities):
    python backend\\build_dataset.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cities import CITIES  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
START_YEAR, END_DATE = 2020, "2025-12-31"   # 6 years x 10 cities
URL = "https://archive-api.open-meteo.com/v1/archive"

DAILY = ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
         "apparent_temperature_mean", "precipitation_sum", "rain_sum", "precipitation_hours",
         "shortwave_radiation_sum", "wind_speed_10m_max", "wind_gusts_10m_max",
         "wind_direction_10m_dominant", "et0_fao_evapotranspiration", "sunshine_duration",
         "daylight_duration"]
HOURLY = ["relative_humidity_2m", "dew_point_2m", "pressure_msl", "surface_pressure", "cloud_cover",
          "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high", "wind_speed_10m",
          "wind_direction_10m", "vapour_pressure_deficit", "soil_moisture_0_to_7cm"]

RAW_COLS = (["city", "date"] + DAILY[:14] + [
    "rh_mean", "rh_min", "rh_max", "dewpoint_mean", "pressure_msl_mean", "pressure_msl_min",
    "pressure_msl_max", "surface_pressure_mean", "cloud_mean", "cloud_max", "cloud_low_mean",
    "cloud_mid_mean", "cloud_high_mean", "wind_speed_mean", "winddir_sin_mean",
    "winddir_cos_mean", "vpd_mean", "vpd_max", "soil_moisture_mean", "pressure_range"])


def parse_response(js, city):
    """Open-Meteo JSON (daily + hourly) -> one row per day with the 36 raw columns."""
    daily = pd.DataFrame(js["daily"]).rename(columns={"time": "date"})
    daily["date"] = pd.to_datetime(daily["date"])
    h = pd.DataFrame(js["hourly"])
    h["date"] = pd.to_datetime(h["time"]).dt.normalize()
    rad = np.deg2rad(h["wind_direction_10m"])
    h["_sin"], h["_cos"] = np.sin(rad), np.cos(rad)
    g = h.groupby("date")
    agg = pd.DataFrame({
        "rh_mean": g["relative_humidity_2m"].mean(), "rh_min": g["relative_humidity_2m"].min(),
        "rh_max": g["relative_humidity_2m"].max(), "dewpoint_mean": g["dew_point_2m"].mean(),
        "pressure_msl_mean": g["pressure_msl"].mean(), "pressure_msl_min": g["pressure_msl"].min(),
        "pressure_msl_max": g["pressure_msl"].max(),
        "surface_pressure_mean": g["surface_pressure"].mean(),
        "cloud_mean": g["cloud_cover"].mean(), "cloud_max": g["cloud_cover"].max(),
        "cloud_low_mean": g["cloud_cover_low"].mean(), "cloud_mid_mean": g["cloud_cover_mid"].mean(),
        "cloud_high_mean": g["cloud_cover_high"].mean(), "wind_speed_mean": g["wind_speed_10m"].mean(),
        "winddir_sin_mean": g["_sin"].mean(), "winddir_cos_mean": g["_cos"].mean(),
        "vpd_mean": g["vapour_pressure_deficit"].mean(), "vpd_max": g["vapour_pressure_deficit"].max(),
        "soil_moisture_mean": g["soil_moisture_0_to_7cm"].mean(),
    }).reset_index()
    agg["pressure_range"] = agg["pressure_msl_max"] - agg["pressure_msl_min"]
    out = daily.merge(agg, on="date", how="left")
    out.insert(0, "city", city)
    return out[RAW_COLS]


CACHE = ROOT / "data" / "cache"          # every downloaded city-year is saved here -> re-runs resume
PAUSE = 8                                 # seconds between requests (keeps under the free minutely limit)


def fetch_year(city, lat, lon, start, end, tries=12):
    """Download one city-year; cached on disk. Retries on rate limits, timeouts and dropped connections."""
    import json
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{city.replace(' ', '_')}_{start[:4]}.json"
    if f.exists():
        return json.loads(f.read_text())
    q = dict(latitude=lat, longitude=lon, start_date=start, end_date=end, timezone="Asia/Karachi",
             daily=",".join(DAILY), hourly=",".join(HOURLY))
    for t in range(tries):
        try:
            r = requests.get(URL, params=q, timeout=(30, 300))
            if r.status_code == 200:
                js = r.json()
                f.write_text(json.dumps(js))
                time.sleep(PAUSE)
                return js
            wait = 65 if r.status_code == 429 else 10 * (t + 1)
            msg = f"HTTP {r.status_code} {r.text[:100]!r}"
            if "Daily" in r.text or "daily" in r.text:
                raise SystemExit(f"Open-Meteo DAILY limit reached ({msg}). Re-run later; finished years are cached.")
        except (requests.exceptions.RequestException, ValueError) as e:
            wait, msg = 20 * (t + 1), f"{type(e).__name__}"
        print(f"   {city} {start[:4]}: {msg} -> retry {t + 1}/{tries} in {wait}s")
        time.sleep(wait)
    raise SystemExit(f"Could not download {city} {start[:4]}. Just re-run the script: finished years are cached.")


def engineer(g):
    """Same feature engineering as the original lab dataset (verified identical on Islamabad/Karachi)."""
    g = g.sort_values("date").reset_index(drop=True).copy()
    doy = g["date"].dt.dayofyear
    g["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    g["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    g["month"] = g["date"].dt.month
    g["is_monsoon"] = g["month"].isin([7, 8, 9]).astype(int)
    g["temp_range"] = g["temperature_2m_max"] - g["temperature_2m_min"]
    g["dewpoint_depression"] = g["temperature_2m_mean"] - g["dewpoint_mean"]
    for k in (1, 2, 3):
        for c in ["precipitation_sum", "rh_mean", "pressure_msl_mean", "dewpoint_mean",
                  "cloud_mean", "temperature_2m_mean"]:
            g[f"{c}_lag{k}"] = g[c].shift(k)
    for w in (3, 7, 14, 30):
        g[f"precip_sum_{w}d"] = g["precipitation_sum"].rolling(w).sum()
    for w in (3, 7):
        g[f"rh_mean_{w}d"] = g["rh_mean"].rolling(w).mean()
    g["pressure_change_1d"] = g["pressure_msl_mean"].diff(1)
    g["pressure_change_3d"] = g["pressure_msl_mean"].diff(3)
    last, dsr = None, []
    for i, p in enumerate(g["precipitation_sum"]):
        if p >= 1:
            last = i
        dsr.append(np.nan if last is None else i - last)
    g["days_since_rain"] = dsr
    nxt = g["precipitation_sum"].shift(-1)
    g["precip_next_day"] = nxt
    g["rain_next_day"] = (nxt >= 1).astype(float).where(nxt.notna())            # rain = >= 1 mm
    g["heavy_next_day"] = (nxt >= 10).astype(float).where(nxt.notna())
    g["rain_class_next_day"] = pd.cut(nxt, [-np.inf, 1, 10, 25, 50, np.inf], right=False,
                                      labels=[0, 1, 2, 3, 4]).astype(float)
    return g


def main():
    frames = []
    for city, (lat, lon) in CITIES.items():
        print("Downloading", city)
        parts = []
        for year in range(START_YEAR, 2026):
            print(f"   {city} {year}", end="\r", flush=True)
            end = f"{year}-12-31" if year < 2025 else END_DATE
            parts.append(parse_response(fetch_year(city, lat, lon, f"{year}-01-01", end), city))
            time.sleep(0.5)
        frames.append(pd.concat(parts, ignore_index=True))
    raw = pd.concat(frames, ignore_index=True)
    (ROOT / "data").mkdir(exist_ok=True)
    raw.to_csv(ROOT / "data" / "raw_daily.csv", index=False)

    ready = pd.concat([engineer(g) for _, g in raw.groupby("city", sort=False)], ignore_index=True)
    ready = ready.dropna(subset=["precip_sum_30d", "rain_next_day"])
    ready.to_csv(ROOT / "data" / "model_ready.csv", index=False)
    print(f"raw_daily.csv: {len(raw)} rows | model_ready.csv: {len(ready)} rows, {ready.shape[1]} columns")

    # data audit: cities whose rain series are almost identical share an ERA5 grid cell
    corr = raw.pivot(index="date", columns="city", values="precipitation_sum").corr().round(3)
    corr.to_csv(ROOT / "data" / "rain_correlation_between_cities.csv")
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(corr.index) for b in corr.columns[i + 1:]
             if corr.loc[a, b] > 0.9]
    print("City pairs with rain correlation > 0.9 (report these in the paper):", pairs or "none")
    print(ready.groupby("city")["rain_next_day"].agg(["size", "mean"]).rename(
        columns={"size": "rows", "mean": "rain_day_rate"}).round(3))


if __name__ == "__main__":
    main()