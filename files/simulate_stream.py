"""Pretend to be an ESP32: stream SYNTHETIC ECG/PPG to the API in small real-time chunks.

For testing the live pipeline only. The signal is generated, not measured, and the
device id defaults to "simulator" so it is never mistaken for a real sensor.

    python simulate_stream.py                       # 100 Hz, 0.25 s chunks, runs until Ctrl+C
    python simulate_stream.py --bpm 130 --duration 60
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import requests


def beat_shape(psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ECG (P-QRS-T) and PPG pulse for beat phase psi in [0, 1)."""
    g = lambda mu, sigma: np.exp(-(((psi - mu) / sigma) ** 2))
    ecg = 0.12 * g(0.20, 0.025) - 0.12 * g(0.295, 0.008) + 1.0 * g(0.31, 0.010) - 0.25 * g(0.325, 0.010) + 0.30 * g(0.55, 0.045)
    ppg = g(0.45, 0.10) + 0.35 * g(0.68, 0.10)
    return ecg, ppg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--device-id", default="simulator")
    parser.add_argument("--fs", type=float, default=100)
    parser.add_argument("--chunk-seconds", type=float, default=0.25)
    parser.add_argument("--bpm", type=float, default=72)
    parser.add_argument("--duration", type=float, default=0, help="seconds to run (0 = until Ctrl+C)")
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    per_chunk = max(1, int(round(args.fs * args.chunk_seconds)))
    session = requests.Session()
    phase, sample_index, start = 0.0, 0, time.monotonic()
    print(f"Streaming synthetic data to {args.api}/api/stream as '{args.device_id}' (Ctrl+C to stop)")
    try:
        while args.duration <= 0 or sample_index / args.fs < args.duration:
            # Wait until this chunk's last sample "exists" in real time.
            due = start + (sample_index + per_chunk) / args.fs
            time.sleep(max(0.0, due - time.monotonic()))
            bpm_now = args.bpm + 4 * np.sin(2 * np.pi * sample_index / args.fs / 20)  # gentle drift
            phases = phase + np.arange(per_chunk) * (bpm_now / 60.0) / args.fs
            phase = float(phases[-1] + (bpm_now / 60.0) / args.fs)
            ecg, ppg = beat_shape(phases % 1.0)
            ecg = ecg + rng.normal(0, 0.01, per_chunk)
            ppg = 30000 + 20000 * ppg + rng.normal(0, 50, per_chunk)  # raw-ADC-like PPG
            sample_index += per_chunk
            payload = {"device_id": args.device_id, "fs": args.fs, "ecg": ecg.round(4).tolist(),
                       "ppg": ppg.round(1).tolist(), "spo2": 98, "body_temp_c": 36.8, "room_temp_c": 24.5, "humidity": 48}
            try:
                session.post(f"{args.api}/api/stream", json=payload, timeout=2).raise_for_status()
            except requests.RequestException as exc:
                print("send failed:", exc)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
