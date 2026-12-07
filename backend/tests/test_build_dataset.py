"""Offline tests for the data builder (no internet): fake Open-Meteo JSON -> raw rows -> features."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from build_dataset import DAILY, HOURLY, RAW_COLS, engineer, parse_response  # noqa: E402

READY_COLS = ["city", "date", "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "apparent_temperature_mean", "precipitation_sum", "rain_sum", "precipitation_hours", "shortwave_radiation_sum", "wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant", "et0_fao_evapotranspiration", "sunshine_duration", "daylight_duration", "rh_mean", "rh_min", "rh_max", "dewpoint_mean", "pressure_msl_mean", "pressure_msl_min", "pressure_msl_max", "surface_pressure_mean", "cloud_mean", "cloud_max", "cloud_low_mean", "cloud_mid_mean", "cloud_high_mean", "wind_speed_mean", "winddir_sin_mean", "winddir_cos_mean", "vpd_mean", "vpd_max", "soil_moisture_mean", "pressure_range", "doy_sin", "doy_cos", "month", "is_monsoon", "temp_range", "dewpoint_depression", "precipitation_sum_lag1", "rh_mean_lag1", "pressure_msl_mean_lag1", "dewpoint_mean_lag1", "cloud_mean_lag1", "temperature_2m_mean_lag1", "precipitation_sum_lag2", "rh_mean_lag2", "pressure_msl_mean_lag2", "dewpoint_mean_lag2", "cloud_mean_lag2", "temperature_2m_mean_lag2", "precipitation_sum_lag3", "rh_mean_lag3", "pressure_msl_mean_lag3", "dewpoint_mean_lag3", "cloud_mean_lag3", "temperature_2m_mean_lag3", "precip_sum_3d", "precip_sum_7d", "precip_sum_14d", "precip_sum_30d", "rh_mean_3d", "rh_mean_7d", "pressure_change_1d", "pressure_change_3d", "days_since_rain", "precip_next_day", "rain_next_day", "heavy_next_day", "rain_class_next_day"]


def fake_json(days=60):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-06-01", periods=days)
    daily = {"time": [d.strftime("%Y-%m-%d") for d in dates]}
    for c in DAILY:
        daily[c] = list(rng.gamma(2, 3, days))
    hours = pd.date_range("2020-06-01", periods=days * 24, freq="h")
    hourly = {"time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours]}
    for c in HOURLY:
        hourly[c] = list(rng.uniform(1, 100, days * 24))
    hourly["wind_direction_10m"] = list(rng.uniform(0, 360, days * 24))
    return {"daily": daily, "hourly": hourly}


def test_raw_columns():
    raw = parse_response(fake_json(), "Multan")
    assert list(raw.columns) == RAW_COLS and len(raw) == 60 and raw["city"].eq("Multan").all()
    assert (raw["pressure_range"] >= 0).all()


def test_model_ready_columns_match_original_project():
    ready = engineer(parse_response(fake_json(), "Multan"))
    assert list(ready.columns) == READY_COLS


def test_target_is_next_day_rain():
    ready = engineer(parse_response(fake_json(), "Multan"))
    exp = (ready["precipitation_sum"].shift(-1) >= 1).astype(float)
    ok = ready["rain_next_day"].notna()
    assert (ready.loc[ok, "rain_next_day"] == exp[ok]).all() and not ok.iloc[-1]
