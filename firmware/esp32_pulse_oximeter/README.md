# ESP32 pulse-oximeter + ECG firmware

This sketch reads the MAX30102 and the OLED integrated into the AikyaNova pulse-oximeter demo board. It also reads ECG from an AD8232 board, shows BPM/SpO₂ and the latest rhythm-model result on the OLED, and sends paired five-second batches (100 samples/s) to this project's FastAPI dashboard. For the SparkFun/Maxim SpO₂ calculation, it separately downsamples the sensor stream to 25 samples/s, as that example expects.

## Wiring

| Module pin | ESP32 DevKit |
| --- | --- |
| MAX30102/OLED VIN | 3V3 |
| MAX30102/OLED GND | GND |
| MAX30102/OLED SDA | D21 / GPIO21 |
| MAX30102/OLED SCL | D22 / GPIO22 |
| AD8232 LO− | D2 / GPIO2 |
| AD8232 LO+ | D4 / GPIO4 |
| AD8232 OUT | VP / GPIO36 |
| AD8232 GND | GND |
| AD8232 3.3V | 3V3 |

The display is already on the pulse-oximeter board's I²C bus. Connect its SDA and SCL once to GPIO21 and GPIO22. Following the How2Electronics AD8232 example, this sketch reads ECG OUT on the ESP32's VP pin (GPIO36), an ADC1 input that remains available while Wi-Fi is enabled. Do not use GPIO13 for ECG analog input with Wi-Fi. Keep all grounds common. The sketch retains your LO− → D2 and LO+ → D4 wiring.

The reference sends ECG values to the Ubidots cloud using MQTT. This version keeps the same AD8232 analog-to-ADC and Wi-Fi graph flow, but sends paired ECG/PPG batches to your local FastAPI API so the existing model and Streamlit monitor can use them; no Ubidots account or token is needed.

## Arduino IDE setup

1. Select an **ESP32 Dev Module** board and the correct USB port.
2. In Library Manager, install **SparkFun MAX3010x Pulse and Proximity Sensor Library**, **Adafruit SSD1306**, and **Adafruit GFX Library**. The SparkFun library includes the `spo2_algorithm.h` helper used here.
3. Open `esp32_pulse_oximeter.ino`. Change `API_URL` to your computer's LAN IPv4 address (run `ipconfig`; use the IPv4 address for the Wi-Fi adapter). Keep the ESP32 and computer on the same Wi-Fi network.
4. Upload. Start FastAPI on the computer with `python -m uvicorn api:app --host 0.0.0.0 --port 8000`, then run Streamlit with `python -m streamlit run app.py`.

The sketch contains the Wi-Fi name and password previously supplied in this chat. Keep this firmware private; remove those values before sharing the file.

## Display and model

The OLED shows the current optical heart-rate and SpO₂ estimates, then the server's rhythm-model output after a batch upload. This project model predicts **AF vs non-AF** only. It is a research prototype, not a diagnosis or a detector for every heart condition. SpO₂ readings and the model output are not validated for clinical use. The API expects both ECG and PPG, so the AD8232 electrodes must be attached and its lead-off pins must indicate a connected signal for a batch to upload.

If the OLED does not initialize, try changing `OLED_ADDRESS` from `0x3C` to `0x3D`. If Wi-Fi joins but uploads fail, check `API_URL`, the computer's firewall, and that FastAPI is listening on port 8000.
