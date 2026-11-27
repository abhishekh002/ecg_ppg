"""Create a labeled manifest from the public MIMIC PERform AF CSV archives."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def subject_id(csv_path: Path) -> str:
    fix_path = csv_path.with_name(csv_path.name.replace("_data.csv", "_fix.txt"))
    if fix_path.exists():
        text = fix_path.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"^Original Subject ID:\s*(.+?)\s*$", text, re.M)
        if match:
            return match.group(1)
    return csv_path.stem.removesuffix("_data")


def entries(folder: Path, rhythm: str, label: str) -> list[dict[str, object]]:
    if not folder.is_dir():
        return []
    rows = []
    for file in sorted(folder.rglob("*_data.csv")):
        # Check the expected paired signal columns before including a record.
        header = pd.read_csv(file, nrows=0)
        missing = {"ECG", "PPG"} - set(header.columns)
        if missing:
            raise SystemExit(f"{file} is missing required columns: {', '.join(sorted(missing))}")
        rows.append({
            "patient_id": subject_id(file),
            "ecg_path": str(file.resolve()),
            "ppg_path": str(file.resolve()),
            "ecg_channel": "ECG",
            "ppg_channel": "PPG",
            "fs": 125,
            "rhythm": rhythm,
            "label_source": label,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--af-dir", type=Path, default=ROOT / "data" / "mimic_perform_af_csv",
                        help="Extracted AF archive folder")
    parser.add_argument("--non-af-dir", type=Path, default=ROOT / "data" / "mimic_perform_non_af_csv",
                        help="Extracted non-AF archive folder")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "manifest.csv")
    args = parser.parse_args()

    rows = entries(args.af_dir, "arrhythmia", "MIMIC PERform AF")
    rows += entries(args.non_af_dir, "normal", "MIMIC PERform non-AF")
    if not any(row["label_source"] == "MIMIC PERform AF" for row in rows):
        raise SystemExit(f"No AF recordings found in {args.af_dir}. Extract mimic_perform_af_csv.zip there.")
    if not any(row["label_source"] == "MIMIC PERform non-AF" for row in rows):
        raise SystemExit(f"No non-AF recordings found in {args.non_af_dir}. Extract mimic_perform_non_af_csv.zip there.")
    frame = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(f"Wrote {len(frame)} recordings ({sum(frame['rhythm'] == 'arrhythmia')} AF, "
          f"{sum(frame['rhythm'] == 'normal')} non-AF) to {args.output.resolve()}")


if __name__ == "__main__":
    main()
