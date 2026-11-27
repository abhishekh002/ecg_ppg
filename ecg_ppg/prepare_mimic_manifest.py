"""Create a compact paired-signal manifest from local MIMIC-III-Ext-PPG files."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--metadata", type=Path, required=True, help="Dataset metadata.csv")
    p.add_argument("--waveform-root", type=Path, required=True,
                   help="Directory under which metadata folder_path values resolve")
    p.add_argument("--output", type=Path, default=Path("data/manifest.csv"))
    p.add_argument("--max-segments", type=int, default=12000,
                   help="Maximum class-stratified rows to keep; use 0 for all rows")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    needed = ["patient", "folder_path", "signal_file_name", "event_rhythm"]
    frame = pd.read_csv(args.metadata, usecols=needed, dtype=str)
    frame = frame.dropna(subset=needed).copy()
    frame["event_rhythm"] = frame["event_rhythm"].str.strip()
    frame = frame[frame["event_rhythm"] != ""]
    if args.max_segments > 0 and len(frame) > args.max_segments:
        # Stratified sampling preserves examples from the normal class and
        # from the much larger pooled non-normal class.
        keep_each = max(1, args.max_segments // 2)
        selected = [part.sample(n=min(keep_each, len(part)), random_state=args.seed)
                    for _, part in frame.groupby(frame["event_rhythm"].str.upper().eq("SR"))]
        frame = pd.concat(selected).sample(frac=1, random_state=args.seed)

    root = args.waveform_root.resolve()
    bases = [(root / folder / filename).with_suffix("")
             for folder, filename in zip(frame["folder_path"], frame["signal_file_name"])]
    frame["record_base"] = [str(path) for path in bases]
    frame["header_exists"] = [path.with_suffix(".hea").is_file() for path in bases]
    frame = frame[frame["header_exists"]].copy()
    if frame.empty:
        raise SystemExit("No WFDB headers found. Check --waveform-root and the downloaded dataset layout.")
    manifest = pd.DataFrame({
        "patient_id": frame["patient"].astype(str),
        "ecg_path": frame["record_base"],
        "ppg_path": frame["record_base"],
        "fs": 125,
        "rhythm": frame["event_rhythm"].astype(str),
    })
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output, index=False)
    print(f"Wrote {len(manifest)} paired-record candidates to {output}")
    print("Records without an ECG channel will be skipped during training.")


if __name__ == "__main__":
    main()
