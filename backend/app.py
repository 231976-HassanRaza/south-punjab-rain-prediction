import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request

BASE = Path(__file__).resolve().parent
BUNDLE = joblib.load(BASE / "models/model_bundle.joblib")
MODEL = BUNDLE["pipeline"]
FEATURES = BUNDLE["features"]
TASK = BUNDLE.get("task", "classification")
LABELS = BUNDLE.get("class_labels", {})
app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify(status="ok", features=len(FEATURES), task=TASK)


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Expected a JSON object"), 400
    missing = [f for f in FEATURES if f not in data]
    extra = [f for f in data if f not in FEATURES]
    if missing or extra:
        return jsonify(error="Input schema mismatch",
                       missing=missing, extra=extra), 400
    frame = pd.DataFrame([[data[f] for f in FEATURES]], columns=FEATURES)
    try:
        # Inference block (fitted sklearn Pipeline: impute -> scale -> one-hot -> RandomForest)
        prediction = MODEL.predict(frame)[0]
        prediction = (prediction.item() if hasattr(prediction, "item")
                      else prediction)
        result = {"prediction": prediction, "task": TASK,
                  "disclaimer": "Research/teaching prototype only. "
                                "Based on ERA5 reanalysis data, not an official forecast."}
        if TASK == "classification" and hasattr(MODEL, "predict_proba"):
            probs = MODEL.predict_proba(frame)[0].tolist()
            result["probabilities"] = probs
            classes = [int(c) for c in MODEL.classes_]
            result["rain_probability"] = probs[classes.index(1)] if 1 in classes else None
        result["label"] = LABELS.get(str(prediction), str(prediction))
        return jsonify(result)
    except (ValueError, TypeError) as exc:
        return jsonify(error="Invalid input", detail=str(exc)), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction processing failed"), 500


if __name__ == "__main__":
    # FLASK_HOST=0.0.0.0 is set inside Docker so the port can be published to the host
    app.run(host=os.environ.get("FLASK_HOST", "127.0.0.1"), port=5000, debug=False)
