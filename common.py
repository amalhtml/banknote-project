"""Shared helpers for the Banknote Authentication project (used by app.py and functional_test.py)."""
import json
import math
from pathlib import Path

import joblib
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

FEATURES = ["variance", "skewness", "curtosis", "entropy"]
FEATURE_HELP = {
    "variance": "Variance of the Wavelet-transformed image",
    "skewness": "Skewness of the Wavelet-transformed image",
    "curtosis": "Curtosis (kurtosis) of the Wavelet-transformed image",
    "entropy": "Entropy of the image",
}


def load_artifacts(model_dir: Path = MODEL_DIR):
    """Load the saved model, scaler and metadata. Nothing is retrained."""
    model = joblib.load(model_dir / "mlp_model.joblib")
    scaler = joblib.load(model_dir / "scaler.joblib")
    with open(model_dir / "meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    return model, scaler, meta


def input_bounds(meta: dict, feature: str):
    """Return (soft_min, soft_max, hard_min, hard_max).

    soft = range seen in the training data.
    hard = training range padded by one full span each side (anything outside is rejected).
    """
    lo, hi = meta["feature_ranges"][feature]
    span = hi - lo
    return lo, hi, lo - span, hi + span


def validate_inputs(values: dict, meta: dict):
    """Validate raw user inputs.

    Returns (errors, warnings, clean_values). Prediction must only run when errors is empty.
    """
    errors, warnings, clean = [], [], {}
    for feat in FEATURES:
        raw = values.get(feat)
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            errors.append(f"'{feat}' is missing. Please enter a value.")
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            errors.append(f"'{feat}' must be a number (got {raw!r}).")
            continue
        if math.isnan(val) or math.isinf(val):
            errors.append(f"'{feat}' must be a finite number.")
            continue
        lo, hi, hard_lo, hard_hi = input_bounds(meta, feat)
        if val < hard_lo or val > hard_hi:
            errors.append(
                f"'{feat}' = {val:g} is far outside the realistic range "
                f"[{hard_lo:.2f}, {hard_hi:.2f}]."
            )
            continue
        if val < lo or val > hi:
            warnings.append(
                f"'{feat}' = {val:g} is outside the training range [{lo:.2f}, {hi:.2f}]; "
                "the prediction may be less reliable."
            )
        clean[feat] = val
    return errors, warnings, clean


def predict(model, scaler, meta: dict, clean: dict):
    """Scale the inputs with the saved scaler and predict with the saved model."""
    x = np.array([[clean[f] for f in FEATURES]], dtype=float)
    x_scaled = scaler.transform(x)
    pred = int(model.predict(x_scaled)[0])
    proba = model.predict_proba(x_scaled)[0]
    class_names = {int(k): v for k, v in meta["class_names"].items()}
    probs = {class_names[int(c)]: float(p) for c, p in zip(model.classes_, proba)}
    return class_names[pred], probs, x_scaled[0]
