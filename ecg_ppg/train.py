"""Train and evaluate an ECG+PPG rhythm classifier from a labeled manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

from .signals import extract_pair_features, load_signal

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
LABEL_MAP = {
    "normal": 0, "sr": 0, "sinus rhythm": 0, "0": 0,
    "arrhythmia": 1, "abnormal": 1, "non-sinus": 1, "1": 1,
}


def parse_label(value: object) -> int:
    text = str(value).strip().lower()
    if text in LABEL_MAP:
        return LABEL_MAP[text]
    # Common multi-rhythm annotation abbreviations: SR is normal; all other
    # annotated rhythms are grouped into the broad abnormal-rhythm class.
    if text == "sr":
        return 0
    if text:
        return 1
    raise ValueError("Empty rhythm label")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS)
    parser.add_argument("--max-records", type=int, default=12000,
                        help="Maximum rows, sampled across binary classes (0 disables the cap).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ecg-channel", default="", help="Optional ECG column/channel name.")
    parser.add_argument("--ppg-channel", default="", help="Optional PPG column/channel name.")
    args = parser.parse_args()

    manifest_path = args.manifest.resolve()
    if not manifest_path.exists():
        raise SystemExit(f"Manifest not found: {manifest_path}\nSee README.md for the required columns and data setup.")
    df = pd.read_csv(manifest_path)
    required = {"patient_id", "ecg_path", "ppg_path", "fs", "rhythm"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Manifest is missing columns: {', '.join(sorted(missing))}")
    df = df.dropna(subset=list(required)).copy()
    df["label"] = df["rhythm"].map(parse_label)
    if args.max_records > 0 and len(df) > args.max_records:
        parts = []
        per_class = max(1, args.max_records // 2)
        for _, group in df.groupby("label"):
            parts.append(group.sample(n=min(per_class, len(group)), random_state=args.seed))
        df = pd.concat(parts).sample(frac=1, random_state=args.seed).reset_index(drop=True)

    X_rows, y_rows, groups, skipped = [], [], [], []
    for row in df.itertuples(index=False):
        try:
            ecg_channel = getattr(row, "ecg_channel", "") or args.ecg_channel
            ppg_channel = getattr(row, "ppg_channel", "") or args.ppg_channel
            ecg = load_signal(row.ecg_path, float(row.fs), ecg_channel or None, kind="ecg")
            ppg = load_signal(row.ppg_path, float(row.fs), ppg_channel or None, kind="ppg")
            X_rows.append(extract_pair_features(ecg, ppg, float(row.fs)))
            y_rows.append(int(row.label))
            groups.append(str(row.patient_id))
        except Exception as exc:  # Bad/incomplete records should not kill a batch run.
            skipped.append({"ecg_path": str(row.ecg_path), "error": str(exc)})
    if not X_rows:
        raise SystemExit("No valid paired records loaded. Check paths, channel names, and sampling rates.")
    X = pd.DataFrame(X_rows).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = np.asarray(y_rows, dtype=np.int64)
    groups = np.asarray(groups)
    if len(np.unique(y)) != 2:
        raise SystemExit("Need both normal and arrhythmia examples to train and evaluate.")
    if len(np.unique(groups)) < 5:
        raise SystemExit("Need at least five distinct patients for patient-separated evaluation.")

    # A group-aware, stratified 5-fold split keeps every patient's records in
    # one fold. Fold 0 is the held-out test set; folds 1-4 form training.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=args.seed)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    y_test, y_train = y[test_idx], y[train_idx]
    if len(np.unique(y_test)) != 2 or len(np.unique(y_train)) != 2:
        raise SystemExit("The patient-group split did not contain both classes. Add more labeled patients per class.")

    model = ExtraTreesClassifier(
        n_estimators=500, min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced", n_jobs=-1, random_state=args.seed,
    )
    model.fit(X.iloc[train_idx], y_train)
    predictions = model.predict(X.iloc[test_idx])
    scores = model.predict_proba(X.iloc[test_idx])[:, list(model.classes_).index(1)]
    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    is_perform_af = "label_source" in df.columns and set(df["label_source"].dropna()) == {
        "MIMIC PERform AF", "MIMIC PERform non-AF"
    }
    metrics = {
        "task": "AF_vs_non_AF (MIMIC PERform)" if is_perform_af else "normal_vs_arrhythmia",
        "evaluation": "held-out patient-group fold; no patient appears in both sets",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
        "sensitivity_arrhythmia": float(recall_score(y_test, predictions, pos_label=1, zero_division=0)),
        "specificity_normal": float(tn / (tn + fp)) if tn + fp else None,
        "precision_arrhythmia": float(precision_score(y_test, predictions, pos_label=1, zero_division=0)),
        "f1_arrhythmia": float(f1_score(y_test, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, scores)) if len(np.unique(y_test)) == 2 else None,
        "confusion_matrix_labels_0_normal_1_arrhythmia": cm.tolist(),
        "classification_report": classification_report(y_test, predictions, labels=[0, 1],
            target_names=["non_AF_normal", "AF_arrhythmia"] if is_perform_af else ["normal", "arrhythmia"],
            output_dict=True, zero_division=0),
        "records_total_used": int(len(y)),
        "records_train": int(len(train_idx)),
        "records_test": int(len(test_idx)),
        "patients_total": int(len(np.unique(groups))),
        "patients_train": int(len(np.unique(groups[train_idx]))),
        "patients_test": int(len(np.unique(groups[test_idx]))),
        "skipped_records": int(len(skipped)),
        "label_rule": ("MIMIC PERform: non-AF=0, AF=1; predicts AF vs non-AF only" if is_perform_af
                       else "normal/SR=0; other non-empty rhythm annotations=1; confirm this grouping for your source labels"),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.output_dir / "ecg_ppg_model.joblib"
    metrics_path = args.output_dir / "metrics.json"
    joblib.dump({"model": model, "feature_columns": list(X.columns), "metrics": metrics}, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({"model": str(model_path), "metrics": str(metrics_path), **{k: metrics[k] for k in (
        "accuracy", "balanced_accuracy", "sensitivity_arrhythmia", "specificity_normal", "roc_auc",
        "records_total_used", "patients_total", "skipped_records")}}, indent=2))
    if skipped:
        (args.output_dir / "skipped_records.json").write_text(json.dumps(skipped, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
