"""FastAPI receiver for ESP32 or other clients sending paired ECG/PPG data.

Ways in (pick one on the device):
  POST /api/stream      small chunks (e.g. 0.25 s) -> true live monitoring
  WS   /ws/ingest       the same chunks over one persistent WebSocket
  POST /api/telemetry   legacy batches of >= 5 s (works, but display lags by a batch)

Ways out:
  WS   /ws/live         browser dashboards subscribe here and get samples as they arrive
  GET  /api/telemetry*  stored history (trends, table) used by the Streamlit app
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import sqlite3
import time
from collections import deque
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterator, Optional

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator
from starlette.concurrency import run_in_threadpool

from ecg_ppg.signals import extract_pair_features

log = logging.getLogger("ecg_ppg.api")

ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("ECG_PPG_DB", ROOT / "data" / "telemetry.sqlite3"))
MODEL_PATH = ROOT / "artifacts" / "ecg_ppg_model.joblib"

# Live-monitoring tunables (environment variables override the defaults).
WINDOW_SECONDS = float(os.environ.get("ECG_PPG_WINDOW_S", 10))          # signal kept per device for the model
MIN_INFER_SECONDS = 5.0                                                  # feature extraction needs >= 5 s
INFER_EVERY_SECONDS = float(os.environ.get("ECG_PPG_INFER_EVERY_S", 5))  # how often the model re-scores a stream
MAX_ROWS = int(os.environ.get("ECG_PPG_MAX_ROWS", 20000))                # history kept in SQLite (0 = unlimited)
STALE_AFTER_SECONDS = 10.0                                               # device counts as offline after this
SCALARS = ("bpm", "spo2", "body_temp_c", "room_temp_c", "humidity")


# --------------------------------------------------------------------------- schemas
def _check_finite(samples: list[float]) -> list[float]:
    if any(not math.isfinite(sample) for sample in samples):
        raise ValueError("Signal samples must be finite numbers")
    return samples


class TelemetryBatch(BaseModel):
    device_id: str = Field(default="esp32", min_length=1, max_length=80)
    recorded_at: Optional[datetime] = None
    fs: float = Field(ge=20, le=2000, description="Signal sampling rate in Hz")
    ecg: list[float] = Field(min_length=100, max_length=60000)
    ppg: list[float] = Field(min_length=100, max_length=60000)
    bpm: Optional[float] = Field(default=None, ge=0, le=300)
    spo2: Optional[float] = Field(default=None, ge=0, le=100)
    body_temp_c: Optional[float] = Field(default=None, ge=20, le=50)
    room_temp_c: Optional[float] = Field(default=None, ge=-20, le=80)
    humidity: Optional[float] = Field(default=None, ge=0, le=100)

    @field_validator("ecg", "ppg")
    @classmethod
    def finite_samples(cls, samples: list[float]) -> list[float]:
        return _check_finite(samples)

    @model_validator(mode="after")
    def aligned_signals(self) -> "TelemetryBatch":
        if len(self.ecg) != len(self.ppg):
            raise ValueError("ECG and PPG batches must have the same number of samples")
        if len(self.ecg) < int(self.fs * 5):
            raise ValueError("Send at least five seconds of paired signal data")
        return self


class StreamChunk(BaseModel):
    """A short slice of paired samples. Send these continuously (a few per second)."""

    device_id: str = Field(default="esp32", min_length=1, max_length=80)
    fs: float = Field(ge=20, le=2000, description="Signal sampling rate in Hz")
    ecg: list[float] = Field(min_length=1, max_length=5000)
    ppg: list[float] = Field(min_length=1, max_length=5000)
    bpm: Optional[float] = Field(default=None, ge=0, le=300)
    spo2: Optional[float] = Field(default=None, ge=0, le=100)
    body_temp_c: Optional[float] = Field(default=None, ge=20, le=50)
    room_temp_c: Optional[float] = Field(default=None, ge=-20, le=80)
    humidity: Optional[float] = Field(default=None, ge=0, le=100)

    @field_validator("ecg", "ppg")
    @classmethod
    def finite_samples(cls, samples: list[float]) -> list[float]:
        return _check_finite(samples)

    @model_validator(mode="after")
    def aligned_signals(self) -> "StreamChunk":
        if len(self.ecg) != len(self.ppg):
            raise ValueError("ECG and PPG chunks must have the same number of samples")
        return self


# --------------------------------------------------------------------------- model + database
@lru_cache(maxsize=1)
def load_model_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def connect_db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    """Commit on success and always close (sqlite's own `with` never closes)."""
    conn = connect_db()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def initialize_db() -> None:
    with db() as conn:
        # WAL lets the dashboard read while the stream writes.
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                recorded_at TEXT NOT NULL,
                received_at TEXT NOT NULL,
                device_id TEXT NOT NULL,
                fs REAL NOT NULL,
                sample_count INTEGER NOT NULL,
                bpm REAL,
                spo2 REAL,
                body_temp_c REAL,
                room_temp_c REAL,
                humidity REAL,
                predicted_label TEXT,
                positive_class TEXT,
                positive_score REAL,
                ecg_preview_json TEXT,
                ppg_preview_json TEXT,
                preview_sample_stride INTEGER
            )
        """)
        # Upgrade databases created by earlier project versions in place.
        present = {row[1] for row in conn.execute("PRAGMA table_info(telemetry)")}
        for name, sql_type in (
            ("ecg_preview_json", "TEXT"),
            ("ppg_preview_json", "TEXT"),
            ("preview_sample_stride", "INTEGER"),
            ("room_temp_c", "REAL"),
            ("humidity", "REAL"),
        ):
            if name not in present:
                conn.execute(f"ALTER TABLE telemetry ADD COLUMN {name} {sql_type}")


class SignalProcessingError(Exception):
    pass


def score_signals(ecg: list[float], ppg: list[float], fs: float, bpm: Optional[float]):
    """Return (bpm, prediction, positive_class, positive_score); raises SignalProcessingError."""
    bundle = load_model_bundle()
    prediction = positive_class = positive_score = None
    inferred_bpm = bpm
    try:
        features = extract_pair_features(ecg, ppg, fs)
        if inferred_bpm is None:
            ppg_rate = features.get("ppg_rate_median_bpm", 0.0)
            inferred_bpm = ppg_rate if ppg_rate > 0 else None
        if bundle is not None:
            columns = bundle["feature_columns"]
            # Preserve the artifact's recorded feature order without requiring pandas
            # in the API runtime. The ExtraTrees model accepts a numeric matrix.
            X = np.asarray([[features.get(key, 0.0) for key in columns]], dtype=np.float64)
            model = bundle["model"]
            predicted = int(model.predict(X)[0])
            scores = model.predict_proba(X)[0]
            positive_score = float(scores[list(model.classes_).index(1)])
            is_af_model = str(bundle["metrics"].get("task", "")).startswith("AF_vs_non_AF")
            positive_class = "AF" if is_af_model else "arrhythmia"
            prediction = ("AF" if predicted else "non-AF") if is_af_model else ("arrhythmia" if predicted else "normal")
    except Exception as exc:
        raise SignalProcessingError(str(exc)) from exc
    return inferred_bpm, prediction, positive_class, positive_score


def store_row(*, recorded_iso, received_iso, device_id, fs, ecg, ppg, scalars, bpm,
              prediction, positive_class, positive_score) -> int:
    stride = max(1, math.ceil(len(ecg) / 600))
    ecg_preview = json.dumps(ecg[::stride][:600])
    ppg_preview = json.dumps(ppg[::stride][:600])
    with db() as conn:
        cursor = conn.execute("""
            INSERT INTO telemetry (
                recorded_at, received_at, device_id, fs, sample_count,
                bpm, spo2, body_temp_c, room_temp_c, humidity,
                predicted_label, positive_class, positive_score,
                ecg_preview_json, ppg_preview_json, preview_sample_stride
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (recorded_iso, received_iso, device_id, fs, len(ecg),
              bpm, scalars.get("spo2"), scalars.get("body_temp_c"),
              scalars.get("room_temp_c"), scalars.get("humidity"),
              prediction, positive_class, positive_score,
              ecg_preview, ppg_preview, stride))
        row_id = cursor.lastrowid
        if MAX_ROWS > 0:  # keep the history table from growing forever on a 24/7 stream
            conn.execute("DELETE FROM telemetry WHERE id <= ?", (row_id - MAX_ROWS,))
    return row_id


def analyze_and_store(device_id: str, fs: float, ecg: list[float], ppg: list[float],
                      scalars: dict, recorded_at: Optional[datetime] = None) -> dict:
    """Score a window of signal, persist it, and return the API response dict. Blocking: run in a thread."""
    bpm, prediction, positive_class, positive_score = score_signals(ecg, ppg, fs, scalars.get("bpm"))
    recorded = recorded_at or datetime.now(timezone.utc)
    if recorded.tzinfo is None:
        recorded = recorded.replace(tzinfo=timezone.utc)
    recorded_iso = recorded.astimezone(timezone.utc).isoformat()
    received_iso = datetime.now(timezone.utc).isoformat()
    row_id = store_row(recorded_iso=recorded_iso, received_iso=received_iso, device_id=device_id, fs=fs,
                       ecg=ecg, ppg=ppg, scalars=scalars, bpm=bpm, prediction=prediction,
                       positive_class=positive_class, positive_score=positive_score)
    return {
        "id": row_id,
        "recorded_at": recorded_iso,
        "device_id": device_id,
        "sample_count": len(ecg),
        "bpm": bpm,
        "spo2": scalars.get("spo2"),
        "body_temp_c": scalars.get("body_temp_c"),
        "room_temp_c": scalars.get("room_temp_c"),
        "humidity": scalars.get("humidity"),
        "prediction": prediction,
        "positive_class": positive_class,
        "positive_class_model_score": positive_score,
        "note": "Research output only; model performance on ESP32 sensor signals has not been validated.",
    }


def vitals_from_result(result: dict) -> dict:
    vitals = {key: result.get(key) for key in SCALARS}
    vitals.update(label=result.get("prediction"), positive_class=result.get("positive_class"),
                  score=result.get("positive_class_model_score"), batch_id=result.get("id"))
    return {key: value for key, value in vitals.items() if value is not None}


# --------------------------------------------------------------------------- live hub
class DeviceState:
    """Rolling signal window + latest vitals for one streaming device."""

    def __init__(self, device_id: str, fs: float):
        self.device_id = device_id
        self.scalars: dict = {}   # latest values the device itself reported
        self.vitals: dict = {}    # what the dashboard shows (device values + model output)
        self.last_seen = 0.0
        self.reset(fs)

    def reset(self, fs: float) -> None:
        self.fs = fs
        capacity = max(1, int(fs * WINDOW_SECONDS))
        self.ecg: deque[float] = deque(maxlen=capacity)
        self.ppg: deque[float] = deque(maxlen=capacity)
        self.new_samples = 0
        self.inferring = False

    def push(self, ecg: list[float], ppg: list[float]) -> None:
        self.ecg.extend(ecg)
        self.ppg.extend(ppg)
        self.new_samples += len(ecg)
        self.last_seen = time.monotonic()

    def begin_inference(self):
        """Return a (ecg, ppg) snapshot if it is time to re-score, else None."""
        if self.inferring or len(self.ecg) < self.fs * MIN_INFER_SECONDS:
            return None
        if self.new_samples < self.fs * INFER_EVERY_SECONDS:
            return None
        self.inferring = True
        self.new_samples = 0
        return list(self.ecg), list(self.ppg)

    @property
    def online(self) -> bool:
        return (time.monotonic() - self.last_seen) <= STALE_AFTER_SECONDS


class LiveHub:
    """Fan-out of live messages to every connected dashboard."""

    def __init__(self) -> None:
        self.devices: dict[str, DeviceState] = {}
        self.subscribers: set[asyncio.Queue] = set()

    def device(self, device_id: str, fs: float) -> DeviceState:
        dev = self.devices.get(device_id)
        if dev is None:
            dev = self.devices[device_id] = DeviceState(device_id, fs)
        elif dev.fs != fs:
            dev.reset(fs)
        return dev

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=500)
        self.subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self.subscribers.discard(queue)

    def publish(self, message: dict) -> None:
        for queue in list(self.subscribers):
            if queue.full():  # a slow client loses its oldest data rather than stalling everyone
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait(message)

    def snapshot(self) -> list[dict]:
        """Recent signal for online devices so a freshly opened dashboard fills immediately."""
        messages = []
        for dev in self.devices.values():
            if not dev.online or not dev.ecg:
                continue
            keep = int(dev.fs * 5)
            messages.append({"type": "samples", "backfill": True, "device_id": dev.device_id, "fs": dev.fs,
                             "ecg": list(dev.ecg)[-keep:], "ppg": list(dev.ppg)[-keep:],
                             "vitals": dict(dev.vitals) or None})
        return messages

    def describe(self) -> list[dict]:
        now = time.monotonic()
        return [{"device_id": d.device_id, "fs": d.fs, "online": d.online,
                 "seconds_since_data": round(now - d.last_seen, 1), "buffered_seconds": round(len(d.ecg) / d.fs, 1),
                 "vitals": d.vitals} for d in self.devices.values()]


hub = LiveHub()
background_tasks: set[asyncio.Task] = set()


async def run_inference(dev: DeviceState, ecg: list[float], ppg: list[float], fs: float) -> None:
    try:
        result = await run_in_threadpool(analyze_and_store, dev.device_id, fs, ecg, ppg, dict(dev.scalars))
        vitals = vitals_from_result(result)
        dev.vitals.update(vitals)
        hub.publish({"type": "vitals", "device_id": dev.device_id, "vitals": vitals})
    except Exception as exc:  # a bad window (flat line, lead off) must not kill the stream
        log.warning("Live scoring skipped for %s: %s", dev.device_id, exc)
    finally:
        dev.inferring = False


async def ingest_chunk(chunk: StreamChunk) -> dict:
    dev = hub.device(chunk.device_id, chunk.fs)
    dev.push(chunk.ecg, chunk.ppg)
    scalars = {key: getattr(chunk, key) for key in SCALARS if getattr(chunk, key) is not None}
    dev.scalars.update(scalars)
    dev.vitals.update(scalars)
    hub.publish({"type": "samples", "device_id": chunk.device_id, "fs": chunk.fs,
                 "ecg": chunk.ecg, "ppg": chunk.ppg, "vitals": scalars or None})
    window = dev.begin_inference()
    if window is not None:
        task = asyncio.create_task(run_inference(dev, window[0], window[1], dev.fs))
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)
    return {"accepted": len(chunk.ecg), "buffered_seconds": round(len(dev.ecg) / dev.fs, 1)}


def publish_batch_to_live(batch: TelemetryBatch, result: dict) -> None:
    """Let dashboards replay a legacy batch at real-time speed (marked `replay` so the client doesn't speed it up)."""
    vitals = vitals_from_result(result)
    step = max(int(batch.fs), 250)
    for start in range(0, len(batch.ecg), step):
        hub.publish({"type": "samples", "replay": True, "device_id": batch.device_id, "fs": batch.fs,
                     "ecg": batch.ecg[start:start + step], "ppg": batch.ppg[start:start + step],
                     "vitals": vitals if start == 0 else None})


# --------------------------------------------------------------------------- app
@asynccontextmanager
async def lifespan(_: FastAPI):
    initialize_db()
    yield


app = FastAPI(
    title="ECG + PPG Telemetry API",
    description="Accept paired ECG/PPG data and stream it live to the dashboard.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError):
    # The default handler echoes the bad input back; a NaN sample from the device
    # then can't be JSON-encoded and the client gets a 500 instead of a 422.
    detail = [{"loc": list(err.get("loc", ())), "msg": err.get("msg", "invalid")} for err in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/", response_class=HTMLResponse)
@app.get("/monitor", response_class=HTMLResponse)
def get_monitor_dashboard():
    dashboard_path = ROOT / "dashboard.html"
    if dashboard_path.exists():
        return FileResponse(str(dashboard_path), media_type="text/html", headers={"Cache-Control": "no-store"})
    return HTMLResponse("<h1>Clinical Oscilloscope Monitor</h1>")


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": load_model_bundle() is not None,
            "live_devices_online": sum(1 for d in hub.devices.values() if d.online),
            "live_viewers": len(hub.subscribers)}


@app.get("/api/live/devices")
def live_devices():
    return hub.describe()


# ---- live ingest
@app.post("/api/stream", status_code=202)
async def receive_stream(chunk: StreamChunk):
    return await ingest_chunk(chunk)


@app.websocket("/ws/ingest")
async def ws_ingest(ws: WebSocket):
    """Device side: send StreamChunk JSON objects; only errors are answered."""
    await ws.accept()
    try:
        while True:
            try:
                chunk = StreamChunk.model_validate(await ws.receive_json())
            except ValidationError as exc:
                await ws.send_json({"error": json.loads(exc.json())})
                continue
            except ValueError as exc:  # not JSON
                await ws.send_json({"error": f"invalid JSON: {exc}"})
                continue
            await ingest_chunk(chunk)
    except WebSocketDisconnect:
        pass


# ---- live viewers
@app.websocket("/ws/live")
async def ws_live(ws: WebSocket):
    await ws.accept()
    queue = hub.subscribe()
    try:
        for message in hub.snapshot():
            await ws.send_json(message)
        await ws.send_json({"type": "hello"})

        async def pump():
            while True:
                await ws.send_json(await queue.get())

        async def watch():  # also swallows client keep-alive pings and notices disconnects
            while True:
                await ws.receive_text()

        tasks = [asyncio.create_task(pump()), asyncio.create_task(watch())]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in done:
            task.exception()  # mark retrieved (disconnects surface here)
    except WebSocketDisconnect:
        pass
    finally:
        hub.unsubscribe(queue)


# ---- legacy batch ingest + history
@app.post("/api/telemetry", status_code=201)
async def receive_telemetry(batch: TelemetryBatch):
    scalars = {key: getattr(batch, key) for key in SCALARS if getattr(batch, key) is not None}
    try:
        result = await run_in_threadpool(analyze_and_store, batch.device_id, batch.fs, batch.ecg, batch.ppg,
                                         scalars, batch.recorded_at)
    except SignalProcessingError as exc:
        raise HTTPException(status_code=422, detail=f"Signal processing failed: {exc}") from exc
    publish_batch_to_live(batch, result)
    return result


@app.get("/api/telemetry")
def list_telemetry(limit: int = Query(default=1000, ge=1, le=5000)):
    with db() as conn:
        rows = conn.execute(
            """SELECT id, recorded_at, received_at, device_id, fs, sample_count,
                      bpm, spo2, body_temp_c, room_temp_c, humidity,
                      predicted_label, positive_class, positive_score
               FROM telemetry ORDER BY id DESC LIMIT ?""", (limit,)
        ).fetchall()
    return [dict(row) for row in rows]


@app.get("/api/telemetry/latest")
def latest_telemetry():
    with db() as conn:
        row = conn.execute("SELECT * FROM telemetry ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


@app.get("/api/telemetry/waveforms")
def recent_waveforms(limit: int = Query(default=20, ge=1, le=100)):
    with db() as conn:
        rows = conn.execute(
            """SELECT id, recorded_at, fs, sample_count, preview_sample_stride,
                      ecg_preview_json, ppg_preview_json
               FROM telemetry ORDER BY id DESC LIMIT ?""", (limit,)
        ).fetchall()
    return [dict(row) for row in reversed(rows)]
