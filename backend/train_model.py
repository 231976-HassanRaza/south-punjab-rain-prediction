"""South Punjab version. Re-creates the notebook's Random Forest as ONE fitted sklearn Pipeline
(imputer -> MinMax scaler -> one-hot city -> RandomForest) and saves
backend/models/model_bundle.joblib  (Stage 4 of the lab manual).

Run from project root:   python backend\\train_model.py
Data covers 2020-2025. Time-ordered split (no shuffling):
    train 2020-2022 | validation 2023 | test 2024-2025
Preprocessing is fitted on the TRAIN years only.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent
RANDOM_STATE = 42
LEAK_COLS = ["precip_next_day", "rain_next_day", "heavy_next_day", "rain_class_next_day"]
TARGET = "rain_next_day"

df = pd.read_csv(ROOT / "data" / "model_ready.csv", parse_dates=["date"])
df = df.dropna(subset=[TARGET]).sort_values(["city", "date"]).reset_index(drop=True)

input_cols = [c for c in df.columns if c not in ["date"] + LEAK_COLS]
year = df["date"].dt.year
train = df[year <= 2022]
val = df[year == 2023]
test = df[year >= 2024]

numeric_cols = train[input_cols].select_dtypes(include=np.number).columns.tolist()
categorical_cols = train[input_cols].select_dtypes(exclude=np.number).columns.tolist()
print("numeric:", len(numeric_cols), "categorical:", categorical_cols)


def make_pipeline(**rf_params):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="mean")),
                          ("sc", MinMaxScaler())]), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
    ])
    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **rf_params)
    return Pipeline([("preprocess", pre), ("model", rf)])


Xtr, ytr = train[input_cols], train[TARGET].astype(int)
Xva, yva = val[input_cols], val[TARGET].astype(int)
Xte, yte = test[input_cols], test[TARGET].astype(int)

# Same grid idea as the notebook (depth capped so the model file stays small enough for GitHub)
grid = [{"n_estimators": 100, "max_depth": 15},
        {"n_estimators": 200, "max_depth": 15},
        {"n_estimators": 200, "max_depth": 20}]
best, best_auc = None, -1
for params in grid:
    p = make_pipeline(**params).fit(Xtr, ytr)
    auc = roc_auc_score(yva, p.predict_proba(Xva)[:, 1])
    print(params, "val AUC = %.4f" % auc)
    if auc > best_auc:
        best, best_auc, best_params = p, auc, params
print("Best params:", best_params)

pred = best.predict(Xte)
prob = best.predict_proba(Xte)[:, 1]
metrics = {
    "best_params": best_params,
    "test_accuracy": accuracy_score(yte, pred),
    "test_precision": precision_score(yte, pred, zero_division=0),
    "test_recall": recall_score(yte, pred, zero_division=0),
    "test_f1": f1_score(yte, pred, zero_division=0),
    "test_roc_auc": roc_auc_score(yte, prob),
    "baseline_always_no_rain_accuracy": 1 - yte.mean(),
    "rows": {"train": len(train), "val": len(val), "test": len(test)},
}
print(json.dumps(metrics, indent=2, default=float))

bundle = {
    "pipeline": best,
    "features": input_cols,          # EXACT training input order (city + numeric)
    "task": "classification",
    "model_version": "1.0",
    "class_labels": {"0": "No rain tomorrow", "1": "Rain tomorrow"},
}
out = ROOT / "backend" / "models" / "model_bundle.joblib"
out.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(bundle, out, compress=3)
print("Saved", out, "size MB = %.1f" % (out.stat().st_size / 1e6), "| features:", len(input_cols))


# ---- per-city test metrics (useful for the paper) ----
per_city = {}
for c, g in test.assign(_p=prob).groupby("city"):
    yy = g[TARGET].astype(int)
    per_city[c] = {"rows": len(g), "rain_rate": float(yy.mean()),
                   "roc_auc": float(roc_auc_score(yy, g["_p"])) if 0 < yy.mean() < 1 else None}
metrics["per_city_test"] = per_city
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

# ---- sample rows for the API tests and the Angular "Load sample" dropdown ----
# For every city: one clear, correctly predicted "rain followed" day and one "dry followed" day.
test = test.assign(_p=prob)
picked = []
for c in sorted(test["city"].unique()):
    g = test[test.city == c]
    # skip a city that has no rain day or no dry day in the test period (avoids a crash)
    if not (g[TARGET] == 1).any() or not (g[TARGET] == 0).any():
        continue
    rainy = g[(g[TARGET] == 1) & (g._p > 0.6)]
    rainy = rainy.iloc[0] if len(rainy) else g[g[TARGET] == 1].sort_values("_p").iloc[-1]
    dry = g[(g[TARGET] == 0) & (g._p < 0.1)]
    dry = dry.iloc[min(100, len(dry) - 1)] if len(dry) else g[g[TARGET] == 0].sort_values("_p").iloc[0]
    picked.append((f"{c} (rain followed)", rainy))
    picked.append((f"{c} (dry followed)", dry))
    print(f"Sample {c}: rain-day {rainy['date'].date()} p={rainy._p:.2f} | dry-day {dry['date'].date()} p={dry._p:.2f}")
samples = pd.DataFrame([r[input_cols] for _, r in picked])
samples.to_csv(ROOT / "data" / "sample_inputs.csv", index=False)

# Feature schema (min/max from the training data) -> JSON for the backend + TypeScript for Angular
schema = []
for c in input_cols:
    if c in categorical_cols:
        opts = sorted(train[c].dropna().unique().tolist())
        schema.append({"name": c, "label": c.replace("_", " ").title(), "kind": "category",
                       "required": True, "options": opts})
    else:
        lo, hi = float(df[c].min()), float(df[c].max())
        pad = 0.05 * (hi - lo)
        lo_b = max(lo - pad, 0.0) if lo >= 0 else lo - pad   # no negative bound for non-negative data
        schema.append({"name": c, "label": c, "kind": "number", "required": True,
                       "min": round(lo_b, 4), "max": round(hi + pad, 4)})
sample_list = [{"title": t, "values": json.loads(samples.iloc[[i]].to_json(orient="records"))[0]}
               for i, (t, _) in enumerate(picked)]
(ROOT / "backend" / "feature_schema.json").write_text(
    json.dumps({"features": schema, "samples": sample_list}, indent=1), encoding="utf-8")

GROUP_MEMBERS = {
    "Location and season": ["city", "doy_sin", "doy_cos", "month", "is_monsoon"],
    "Temperature and dew point": ["temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
                                  "apparent_temperature_mean", "dewpoint_mean", "temp_range",
                                  "dewpoint_depression"],
    "Rain today": ["precipitation_sum", "rain_sum", "precipitation_hours"],
    "Cloud, radiation and daylight": ["shortwave_radiation_sum", "et0_fao_evapotranspiration",
                                      "sunshine_duration", "daylight_duration", "cloud_mean", "cloud_max",
                                      "cloud_low_mean", "cloud_mid_mean", "cloud_high_mean"],
    "Wind": ["wind_speed_10m_max", "wind_gusts_10m_max", "wind_direction_10m_dominant",
             "wind_speed_mean", "winddir_sin_mean", "winddir_cos_mean"],
    "Humidity, pressure and moisture": ["rh_mean", "rh_min", "rh_max", "pressure_msl_mean",
                                        "pressure_msl_min", "pressure_msl_max", "surface_pressure_mean",
                                        "vpd_mean", "vpd_max", "soil_moisture_mean", "pressure_range"],
}
def group_of(name):
    for g, members in GROUP_MEMBERS.items():
        if name in members:
            return g
    if "_lag" in name:
        return "Previous days (lag 1-3)"
    return "Rolling windows and trends"
for f in schema:
    f["group"] = group_of(f["name"])
ts = ("export type Feature = {\n  name: string;\n  label: string;\n  group: string;\n"
      "  kind: 'number' | 'category';\n  required: boolean;\n  options?: string[];\n"
      "  min?: number;\n  max?: number;\n};\n\n"
      f"// Generated by backend/train_model.py: {len(input_cols)} raw inputs (city + numeric).\n"
      "// Names and ORDER match backend/models/model_bundle.joblib exactly.\n"
      "export const FEATURES: Feature[] = " + json.dumps(schema, indent=2) + ";\n\n"
      "export type Sample = { title: string; values: Record<string, string | number | null> };\n"
      "export const SAMPLES: Sample[] = "
      + json.dumps(sample_list, indent=2) + ";\n")
(ROOT / "frontend" / "src" / "app" / "feature-schema.ts").write_text(ts, encoding="utf-8")
print("Wrote data/sample_inputs.csv, backend/feature_schema.json, frontend/src/app/feature-schema.ts")