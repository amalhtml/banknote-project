"""Generates the functional-test and error-handling tables for report Chapter 5.5.
Run AFTER train.py:  python functional_test.py   -> figures/functional_test.csv, figures/error_handling_test.csv
"""
import pandas as pd

from common import FEATURES, load_artifacts, predict, validate_inputs

model, scaler, meta = load_artifacts()

# ---- Functional tests: held-out sample rows with known labels ----
rows = []
for i, s in enumerate(meta["samples"], 1):
    errors, warns, clean = validate_inputs(s["features"], meta)
    label, probs, _ = predict(model, scaler, meta, clean)
    rows.append({
        "test": f"F{i}",
        **{f: round(s["features"][f], 4) for f in FEATURES},
        "expected": s["true_label"],
        "predicted": label,
        "confidence": f"{probs[label]:.2%}",
        "result": "PASS" if label == s["true_label"] else "FAIL",
    })
func = pd.DataFrame(rows)
func.to_csv("figures/functional_test.csv", index=False)
print(func.to_string(index=False))

# ---- Error-handling tests: invalid / missing / out-of-range inputs ----
valid = dict(meta["samples"][0]["features"])
cases = [
    ("Missing value (variance empty)", {**valid, "variance": None}, True),
    ("Missing value (all empty)", {f: None for f in FEATURES}, True),
    ("Text input", {**valid, "skewness": "abc"}, True),
    ("NaN input", {**valid, "curtosis": float("nan")}, True),
    ("Infinity input", {**valid, "entropy": float("inf")}, True),
    ("Extreme value (1e6)", {**valid, "variance": 1e6}, True),
    ("Extreme negative (-1e6)", {**valid, "skewness": -1e6}, True),
    ("Slightly outside training range", {**valid, "variance": meta["feature_ranges"]["variance"][1] + 0.5}, False),
    ("Valid input", valid, False),
]
rows = []
for name, vals, should_error in cases:
    errors, warns, _ = validate_inputs(vals, meta)
    got_error = bool(errors)
    rows.append({
        "test": name,
        "expected": "Rejected with error" if should_error else ("Accepted + warning" if "Slightly" in name else "Accepted"),
        "actual": ("Rejected: " + errors[0]) if got_error else ("Accepted + warning" if warns else "Accepted"),
        "result": "PASS" if got_error == should_error else "FAIL",
    })
err = pd.DataFrame(rows)
err.to_csv("figures/error_handling_test.csv", index=False)
print()
print(err.to_string(index=False))
