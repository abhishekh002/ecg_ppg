# ECG + PPG rhythm screening

This project trains a binary classifier for **normal rhythm vs an annotated non-normal/arrhythmia rhythm** from synchronized ECG and PPG segments. It includes waveform feature extraction, patient-separated evaluation, a command-line predictor, and a Streamlit interface.

## Accuracy and data status

The project now includes a preliminary model trained on the public MIMIC PERform AF dataset. Its held-out split kept patients separate: **6 of 7 test patients were classified correctly (85.7% accuracy)**, with **83.3% balanced accuracy**, **100% AF sensitivity (4/4)**, and **66.7% non-AF specificity (2/3)**. See `artifacts/metrics.json` for the confusion matrix and other scores.

Treat this as an early result only: the dataset has 35 subjects, and the held-out test fold has just 7. This model distinguishes AF from non-AF in that cohort; it is not validated for every kind of arrhythmia or other populations. The local health telemetry CSVs contain summary values rather than paired ECG and PPG waveforms with rhythm labels. The local MIT-BIH Arrhythmia files contain ECG annotations but no paired PPG.

For broader rhythm labels and more training examples, PhysioNet's [MIMIC-III-Ext-PPG](https://physionet.org/content/mimic-iii-ext-ppg/1.1.0/) remains a potential source. It provides 30-second PPG segments, rhythm labels, and simultaneous ECG where available. Its access is restricted and requires PhysioNet credentialing, CITI training, and a data-use agreement. Follow the source's terms; this project does not download it. Other paired datasets can be used if they include reliable rhythm labels and patient IDs.

An accuracy number is generated only by `python -m ecg_ppg.train`, on a held-out patient fold. Accuracy alone can hide class imbalance, so the report also includes balanced accuracy, sensitivity, specificity, precision, F1, ROC-AUC, and a confusion matrix. Split by patient is mandatory to avoid signal segments from the same person leaking into both sets.

## 1. Install

Use Python 3.10 or newer in a virtual environment:

```powershell
cd E:\project\ecg_ppg
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Prepare paired labeled segments

Copy authorized signal files under `data/raw/`. Create `data/manifest.csv` using `data/manifest.template.csv` as the example. Each row describes one synchronized segment and needs these columns:

| Column | Meaning |
|---|---|
| `patient_id` | Stable patient/subject identifier; required for leakage-safe splitting |
| `ecg_path` | ECG CSV file, or WFDB record path (`.hea` suffix optional) |
| `ppg_path` | Paired PPG CSV file, or WFDB record path |
| `fs` | Sampling rate in Hz; WFDB header rate must match |
| `rhythm` | `normal`/`SR` for class 0; a non-empty abnormal rhythm annotation for class 1 |

CSV signals should have a numeric signal column; by default the first numeric column is used. Provide `--ecg-channel` and `--ppg-channel` when a CSV has multiple columns. WFDB records require `wfdb`; by default the first suitable channel is used (the `--*-channel` options can select a named channel). Signals should be paired, have the same sampling rate, and contain at least five seconds of finite samples.

### MIMIC-III-Ext-PPG manifest helper

After you have approved access and downloaded the dataset, the helper can create a sampled manifest from its `metadata.csv` and WFDB files:

```powershell
python -m ecg_ppg.prepare_mimic_manifest --metadata "D:\mimic_ppg\metadata.csv" --waveform-root "D:\mimic_ppg" --output data/manifest.csv --max-segments 12000
```

The helper points ECG and PPG at the same WFDB record; training selects ECG lead II and PPG/PLETH by header name and skips records without usable paired channels. It samples across the normal and pooled non-normal labels. For your own datasets, use the CSV manifest format above.

### Public MIMIC PERform AF alternative

For AF versus non-AF, you can use the public [MIMIC PERform AF dataset](https://zenodo.org/records/15906524). It has only 35 people (19 AF and 16 non-AF), so its evaluation will be uncertain and should not be presented as performance for every arrhythmia. Download the AF and non-AF CSV ZIPs, then extract them to:

```text
data/mimic_perform_af_csv/
data/mimic_perform_non_af_csv/
```

Create a manifest for those paired ECG/PPG recordings with:

```powershell
python -m ecg_ppg.prepare_mimic_perform_manifest
```

Then train with `python -m ecg_ppg.train`. The helper reads `ECG` and `PPG` columns at 125 Hz and groups by the subject ID in each `_fix.txt` file. In this dataset, AF is the positive class and non-AF is treated as the normal comparison class. Follow the dataset's license and cite its source.

**Check the source label definitions before training.** The default binary rule treats sinus rhythm (`SR`) as normal and every other non-empty rhythm label as arrhythmia/non-normal. This broad grouping may include tachycardia, bradycardia, paced rhythms, and other labels that are not equivalent clinical diagnoses. Edit `parse_label()` in `ecg_ppg/train.py` to match your approved target definition. Do not label unlabeled data as normal.

## 3. Train and get measured accuracy

```powershell
python -m ecg_ppg.train --manifest data/manifest.csv
```

Training defaults to at most 12,000 manifest rows, sampled across classes. Use `--max-records 0` to process every row (this can take substantial time). The first fold of a stratified five-fold patient-group split is held out for final evaluation. The fitted model and measured metrics are saved under `artifacts/`.

If the script reports that a class is missing from a fold, add more distinct patients for each class. Do not change to a random segment split to inflate the reported score.

## 4. Run the app or command-line prediction

Start the API and dashboard in two terminals from `E:\project\ecg_ppg`:

Terminal 1:

```powershell
uvicorn api:app --host 0.0.0.0 --port 8000
```

Terminal 2:

```powershell
streamlit run app.py
```

The oscilloscope monitor at the top of the Streamlit page (also available on its own at `http://127.0.0.1:8000/`) is fed by a WebSocket and draws ECG and PPG sample by sample in real time. The Streamlit sidebar controls (pause, or a 1, 2, 5, or 10 second interval) apply to the vitals cards, trend charts, and table below it. The history control supports up to 5,000 readings, and you can also submit paired ECG/PPG CSV columns as a batch. The API stores scored readings, model outputs, and up to 600 downsampled points per waveform in `data/telemetry.sqlite3` (the newest 20,000 rows are kept; set `ECG_PPG_MAX_ROWS` to change this, or `0` for no limit). Open `http://127.0.0.1:8000/docs` to see the interactive API documentation.

The ESP32 acquisition follows the [How2Electronics AD8232 + ESP32 ECG monitor](https://how2electronics.com/iot-ecg-monitoring-ad8232-sensor-esp32/) signal path: AD8232 analog OUT goes to ESP32 VP/GPIO36, and Wi-Fi carries ECG readings to a live graph. This project routes the paired ECG and MAX30102 PPG batches to its local FastAPI dashboard instead of the article's Ubidots MQTT cloud service. Keep the existing LO− → D2 and LO+ → D4 connections shown in the firmware guide.

### Live monitoring (recommended)

For a true live display, have the ESP32 send **short chunks continuously** (about 0.1 to 0.5 s of samples, a few times per second) instead of 5-second batches:

```json
POST http://<COMPUTER_LAN_IP>:8000/api/stream
{"device_id": "esp32-01", "fs": 100, "ecg": [ ...25 samples... ], "ppg": [ ...25 samples... ], "spo2": 98, "body_temp_c": 36.8}
```

- `ecg` and `ppg` must be the same length (1 to 5,000 samples). `bpm`, `spo2`, `body_temp_c`, `room_temp_c`, and `humidity` are optional and can be sent with any chunk.
- The same JSON objects can be sent over one persistent WebSocket at `ws://<COMPUTER_LAN_IP>:8000/ws/ingest`, which has less overhead than an HTTP request per chunk. Only errors are answered.
- The API keeps a rolling 10 s window per device, re-scores it every 5 s (`ECG_PPG_INFER_EVERY_S`), stores the result in the history, and pushes updated vitals to the monitor. If the device sends no `bpm`, it is estimated from the PPG.
- If data stops, the trace freezes and the status line shows `SIGNAL LOST`. The numbers are blanked after 15 s so stale readings never look current. The monitor never draws placeholder or synthetic data.
- To try it without hardware: `python simulate_stream.py` streams **synthetic** data under the device id `simulator`.
- The old `POST /api/telemetry` batches still work. The monitor replays each batch at real-time speed, so the display trails the sensor by about one batch length.

### ESP32 input format

Send each batch as JSON to `POST /api/telemetry`. The arrays must be synchronized, equal in length, contain at least five seconds at the specified sample rate, and have at most 60,000 samples each. `bpm`, `spo2`, and `body_temp_c` are optional device readings.

```json
{
  "device_id": "esp32-01",
  "fs": 125,
  "ecg": [0.12, 0.15, 0.10],
  "ppg": [0.32, 0.35, 0.33],
  "bpm": 76,
  "spo2": 98,
  "body_temp_c": 36.8,
  "room_temp_c": 24.0,
  "humidity": 50
}
```

The short arrays above only illustrate the field names; send enough samples to cover five seconds. For an ESP32 on the same Wi-Fi, use the computer's LAN IP in `http://<COMPUTER_LAN_IP>:8000/api/telemetry` (find it with `ipconfig`), not `127.0.0.1`. The current model predicts AF vs non-AF and has not been validated on this ESP32 sensor; treat the output as research-only. Keep the API on a trusted local network.

For CSV inputs from PowerShell:

```powershell
python -m ecg_ppg.predict --ecg data/raw/ecg.csv --ppg data/raw/ppg.csv --fs 100
```

The output includes the held-out patient accuracy from the saved training report. Model scores are not calibrated probabilities. This is a research prototype and not a medical device or diagnosis; use clinical review for any health decision.

## Model notes

The baseline is an Extra Trees classifier over deterministic ECG, PPG, rhythm-interval, and cross-signal rate agreement features. This is a practical small-data baseline, not a claim that it is universally optimal. The reported score applies only to the dataset, label definition, and patient population used for training.
