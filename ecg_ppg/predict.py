"""Command-line prediction for one paired ECG and PPG segment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .signals import extract_pair_features, load_signal

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ecg", type=Path, required=True)
    p.add_argument("--ppg", type=Path, required=True)
    p.add_argument("--fs", type=float, required=True, help="Sampling rate in Hz")
    p.add_argument("--model", type=Path, default=ROOT / "artifacts" / "ecg_ppg_model.joblib")
    p.add_argument("--ecg-channel", default="")
    p.add_argument("--ppg-channel", default="")
    args = p.parse_args()
    if not args.model.exists():
        raise SystemExit("No trained model found. Run: python -m ecg_ppg.train")
    bundle = joblib.load(args.model)
    ecg = load_signal(args.ecg, args.fs, args.ecg_channel or None, kind="ecg")
    ppg = load_signal(args.ppg, args.fs, args.ppg_channel or None, kind="ppg")
    features = extract_pair_features(ecg, ppg, args.fs)
    X = pd.DataFrame([{c: features.get(c, 0.0) for c in bundle["feature_columns"]}])
    model = bundle["model"]
    prediction = int(model.predict(X)[0])
    scores = model.predict_proba(X)[0]
    score = float(scores[list(model.classes_).index(1)])
    perform_af = str(bundle["metrics"]["task"]).startswith("AF_vs_non_AF")
    predicted_name = ("AF" if prediction == 1 else "non-AF") if perform_af else ("arrhythmia" if prediction == 1 else "normal")
    print(json.dumps({
        "prediction": predicted_name,
        "positive_class": "AF" if perform_af else "arrhythmia",
        "positive_class_model_score": score,
        "negative_class_model_score": float(scores[list(model.classes_).index(0)]),
        "held_out_patient_accuracy": bundle["metrics"]["accuracy"],
        "note": "Research screening output; not a medical diagnosis. Model scores are not calibrated probabilities.",
    }, indent=2))


if __name__ == "__main__":
    main()
