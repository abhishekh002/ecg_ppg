/*
 * ESP32 -> FastAPI streamer: AD8232 (ECG) + MAX30102 (PPG) + DS18B20 (body temp) + DHT22 (room temp/humidity)
 * Posts 25-sample chunks at 100 Hz to http://<API_HOST>:8000/api/stream
 *
 * Libraries: SparkFun MAX3010x, OneWire, DallasTemperature, DHT sensor library (Adafruit)
 * Research prototype only - not a medical device.
 */
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include "MAX30105.h"
#include <OneWire.h>
#include <DallasTemperature.h>
#include <DHT.h>

// ---------- EDIT THESE ----------
const char* WIFI_SSID = "abhishekh";
const char* WIFI_PASS = "tiwari";
const char* API_HOST  = "192.168.1.50";   // your computer's LAN IP
const int   API_PORT  = 8000;
const char* DEVICE_ID = "esp32-01";
// --------------------------------

// Pins
#define ECG_PIN   36
#define LO_MINUS  2
#define LO_PLUS   4
#define DS_PIN    15
#define DHT_PIN   5
#define DHT_TYPE  DHT22

// Streaming
const int   FS          = 100;                 // Hz
const int   CHUNK       = 25;                  // samples per POST (0.25 s)
const uint32_t PERIOD_US = 1000000UL / FS;

MAX30105 ppgSensor;
OneWire oneWire(DS_PIN);
DallasTemperature ds18(&oneWire);
DHT dht(DHT_PIN, DHT_TYPE);

struct Chunk {
  float ecg[CHUNK];
  float ppg[CHUNK];
  float bodyTemp, roomTemp, humidity;   // NAN when unavailable
};

QueueHandle_t chunkQueue;

float bodyTemp = NAN, roomTemp = NAN, humidity = NAN;
uint32_t lastIR = 0;

// ---------- sender task (core 0) so HTTP never blocks sampling ----------
void senderTask(void*) {
  Chunk c;
  HTTPClient http;
  String url = String("http://") + API_HOST + ":" + API_PORT + "/api/stream";
  http.setReuse(true);
  for (;;) {
    if (xQueueReceive(chunkQueue, &c, portMAX_DELAY) != pdTRUE) continue;
    if (WiFi.status() != WL_CONNECTED) { WiFi.reconnect(); continue; }

    String json;
    json.reserve(1200);
    json += "{\"device_id\":\""; json += DEVICE_ID; json += "\",\"fs\":"; json += FS;
    json += ",\"ecg\":[";
    for (int i = 0; i < CHUNK; i++) { if (i) json += ','; json += String(c.ecg[i], 4); }
    json += "],\"ppg\":[";
    for (int i = 0; i < CHUNK; i++) { if (i) json += ','; json += String(c.ppg[i], 0); }
    json += "]";
    if (!isnan(c.bodyTemp)) { json += ",\"body_temp_c\":"; json += String(c.bodyTemp, 2); }
    if (!isnan(c.roomTemp)) { json += ",\"room_temp_c\":"; json += String(c.roomTemp, 1); }
    if (!isnan(c.humidity)) { json += ",\"humidity\":"; json += String(c.humidity, 0); }
    json += "}";

    http.begin(url);
    http.addHeader("Content-Type", "application/json");
    http.setTimeout(2000);
    int code = http.POST(json);
    if (code != 200 && code != 201 && code != 202 && code != 204) {
      Serial.printf("POST failed: %d\n", code);
    }
    http.end();
  }
}

void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("WiFi");
  while (WiFi.status() != WL_CONNECTED) { delay(400); Serial.print('.'); }
  Serial.print(" connected, IP: "); Serial.println(WiFi.localIP());
}

void setup() {
  Serial.begin(115200);
  pinMode(LO_PLUS, INPUT);
  pinMode(LO_MINUS, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(ECG_PIN, ADC_11db);

  Wire.begin(21, 22);
  Wire.setClock(400000);
  if (!ppgSensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("MAX30102 not found - check wiring");
    while (true) delay(1000);
  }
  // ledBrightness, sampleAverage, ledMode(2=Red+IR), sampleRate, pulseWidth, adcRange
  ppgSensor.setup(0x3F, 1, 2, FS, 411, 16384);

  ds18.begin();
  ds18.setWaitForConversion(false);
  dht.begin();

  connectWiFi();

  chunkQueue = xQueueCreate(8, sizeof(Chunk));
  xTaskCreatePinnedToCore(senderTask, "sender", 8192, nullptr, 1, nullptr, 0);
}

void loop() {
  static Chunk c;
  static int n = 0;
  static uint32_t nextTick = micros();
  static uint32_t lastTempMs = 0;
  static bool dsPending = false;

  // Slow sensors: DS18B20 every 2 s (non-blocking), DHT22 every 4 s
  uint32_t now = millis();
  if (!dsPending && now - lastTempMs > 2000) { ds18.requestTemperatures(); dsPending = true; lastTempMs = now; }
  if (dsPending && now - lastTempMs > 800) {
    float t = ds18.getTempCByIndex(0);
    if (t > -50 && t < 85) bodyTemp = t;
    dsPending = false;
  }
  static uint32_t lastDht = 0;
  if (now - lastDht > 4000) {
    lastDht = now;
    float h = dht.readHumidity(), t = dht.readTemperature();
    if (!isnan(h)) humidity = h;
    if (!isnan(t)) roomTemp = t;
  }

  // Fixed-rate sampling
  if ((int32_t)(micros() - nextTick) < 0) return;
  nextTick += PERIOD_US;

  // PPG: drain FIFO, keep newest IR sample
  ppgSensor.check();
  while (ppgSensor.available()) {
    lastIR = ppgSensor.getFIFOIR();
    ppgSensor.nextSample();
  }

  bool leadsOff = digitalRead(LO_PLUS) || digitalRead(LO_MINUS);
  if (leadsOff) {
    // Don't send flat/garbage ECG; restart the chunk
    n = 0;
    static uint32_t lastMsg = 0;
    if (millis() - lastMsg > 2000) { Serial.println("Leads off - attach electrodes"); lastMsg = millis(); }
    return;
  }

  c.ecg[n] = analogReadMilliVolts(ECG_PIN) / 1000.0f;   // volts
  c.ppg[n] = (float)lastIR;                             // raw IR counts
  n++;

  if (n >= CHUNK) {
    c.bodyTemp = bodyTemp; c.roomTemp = roomTemp; c.humidity = humidity;
    if (xQueueSend(chunkQueue, &c, 0) != pdTRUE) Serial.println("queue full - dropping chunk");
    n = 0;
  }
}