/*
  ESP32 ECG monitor with 128x64 I2C OLED and optional MAX30102.

  AD8232: OUT -> GPIO36/VP, LO- -> GPIO2, LO+ -> GPIO4, 3V3, GND.
  OLED:   SDA -> GPIO21, SCL -> GPIO22, VIN -> 3V3, GND.
  MAX30102 (optional): SDA -> GPIO21, SCL -> GPIO22, VIN -> 3V3, GND.

  Libraries:
    - Adafruit SSD1306
    - Adafruit GFX
    - SparkFun MAX3010x

  API must be running with the updated project files. Research/demo only;
  this is not a medical device or a diagnosis.
*/

#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "MAX30105.h"

// Wi-Fi and API settings
const char* WIFI_SSID = "realme narzo 60 5G";
const char* WIFI_PASS = "f6pqseek";
const char* API_BASE  = "http://10.243.74.31:8000"; // laptop IPv4; check with ipconfig
const char* DEVICE_ID = "esp32-01";

// Wiring
constexpr int ECG_PIN  = 36; // AD8232 OUT -> VP / GPIO36
constexpr int LO_MINUS = 2;  // AD8232 LO- -> GPIO2
constexpr int LO_PLUS  = 4;  // AD8232 LO+ -> GPIO4
constexpr int SDA_PIN  = 21;
constexpr int SCL_PIN  = 22;

constexpr int FS = 100;
constexpr int CHUNK = 25;
constexpr int OLED_WIDTH = 128;
constexpr int OLED_HEIGHT = 64;
constexpr int HISTORY = 128;

Adafruit_SSD1306 display(OLED_WIDTH, OLED_HEIGHT, &Wire, -1);
MAX30105 ppgSensor;

QueueHandle_t chunkQueue;
SemaphoreHandle_t i2cMutex;

struct SampleChunk {
  uint16_t ecg[CHUNK];
  uint32_t ppg[CHUNK];
  bool hasPpg;
};

volatile bool ecgLeadsConnected = false;
volatile bool ppgConnected = false;
volatile int latestEcgAdc = 0;
volatile int httpStatus = 0;

bool oledReady = false;
uint16_t ecgHistory[HISTORY] = {};
volatile uint16_t historyHead = 0;
volatile uint32_t lastPpgProbeMs = 0;

uint32_t lastWifiAttemptMs = 0;
uint32_t lastHealthCheckMs = 0;
uint32_t lastDisplayMs = 0;

void probePpg() {
  if (millis() - lastPpgProbeMs < 2000) return;
  lastPpgProbeMs = millis();

  if (xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(20)) != pdTRUE) return;

  Wire.beginTransmission(0x57); // MAX30102 I2C address
  const bool found = (Wire.endTransmission() == 0);

  if (found && !ppgConnected) {
    ppgConnected = ppgSensor.begin(Wire, I2C_SPEED_FAST);
    if (ppgConnected) {
      ppgSensor.setup(0x3F, 1, 2, FS, 411, 16384);
      Serial.println("MAX30102 connected");
    }
  } else if (!found && ppgConnected) {
    ppgConnected = false;
    Serial.println("MAX30102 disconnected; sending ECG only");
  }

  xSemaphoreGive(i2cMutex);
}

void samplerTask(void*) {
  SampleChunk chunk = {};
  int count = 0;
  bool leadOffInChunk = false;
  TickType_t lastWake = xTaskGetTickCount();

  for (;;) {
    vTaskDelayUntil(&lastWake, pdMS_TO_TICKS(10)); // 100 samples/second
    probePpg();

    const bool leadsOff = digitalRead(LO_PLUS) || digitalRead(LO_MINUS);
    ecgLeadsConnected = !leadsOff;

    if (leadsOff) {
      count = 0;
      leadOffInChunk = true;
      continue;
    }

    const uint16_t adc = analogRead(ECG_PIN);
    latestEcgAdc = adc;

    ecgHistory[historyHead] = adc;
    historyHead = (historyHead + 1) % HISTORY;

    chunk.ecg[count] = adc;
    chunk.hasPpg = ppgConnected;

    if (ppgConnected &&
        xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(5)) == pdTRUE) {
      ppgSensor.check();
      bool gotSample = false;

      while (ppgSensor.available()) {
        chunk.ppg[count] = ppgSensor.getFIFOIR();
        ppgSensor.nextSample();
        gotSample = true;
      }

      xSemaphoreGive(i2cMutex);

      if (!gotSample) {
        chunk.ppg[count] = (count > 0) ? chunk.ppg[count - 1] : 0;
      }
    }

    ++count;

    if (count >= CHUNK) {
      if (!leadOffInChunk) {
        if (xQueueSend(chunkQueue, &chunk, 0) != pdTRUE) {
          Serial.println("Upload queue full; chunk dropped");
        }
      }
      count = 0;
      leadOffInChunk = false;
    }
  }
}

void sendChunk(const SampleChunk& chunk) {
  if (WiFi.status() != WL_CONNECTED) {
    httpStatus = -1;
    return;
  }

  String body;
  body.reserve(1000);
  body = "{\"device_id\":\"";
  body += DEVICE_ID;
  body += "\",\"fs\":";
  body += FS;
  body += ",\"ecg\":[";

  for (int i = 0; i < CHUNK; ++i) {
    if (i) body += ',';
    body += String(chunk.ecg[i]);
  }

  body += "],\"ppg\":";

  if (chunk.hasPpg) {
    body += '[';
    for (int i = 0; i < CHUNK; ++i) {
      if (i) body += ',';
      body += String(chunk.ppg[i]);
    }
    body += ']';
  } else {
    body += "null"; // No fake PPG signal
  }

  body += '}';

  HTTPClient http;
  http.begin(String(API_BASE) + "/api/stream");
  http.addHeader("Content-Type", "application/json");
  http.setTimeout(2500);

  httpStatus = http.POST(body);

  if (httpStatus >= 200 && httpStatus < 300) {
    Serial.printf("Upload OK: HTTP %d; PPG %s\n",
                  httpStatus, chunk.hasPpg ? "connected" : "absent");
  } else {
    Serial.printf("POST failed: HTTP %d\n", httpStatus);
    if (httpStatus > 0) Serial.println(http.getString());
  }

  http.end();
}

void checkApi() {
  if (WiFi.status() != WL_CONNECTED) return;
  if (millis() - lastHealthCheckMs < 5000) return;
  lastHealthCheckMs = millis();

  HTTPClient http;
  http.begin(String(API_BASE) + "/api/health");
  http.setTimeout(1500);
  httpStatus = http.GET();
  http.end();
}

void drawDisplay() {
  if (!oledReady || millis() - lastDisplayMs < 150) return;
  lastDisplayMs = millis();

  if (xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(20)) != pdTRUE) return;

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);

  display.setCursor(0, 0);
  display.print("ECG ");
  display.print(ecgLeadsConnected ? "LEADS OK" : "LEADS OFF");

  display.setCursor(0, 10);
  display.print("WiFi ");
  display.print(WiFi.status() == WL_CONNECTED ? "OK" : "OFF");
  display.print("  API ");
  if (httpStatus == 202 || httpStatus == 200) display.print("OK");
  else if (httpStatus < 0) display.print("ERR");
  else display.print("...");

  display.setCursor(0, 20);
  display.print("PPG ");
  display.print(ppgConnected ? "CONNECTED" : "NOT CONNECTED");
  display.setCursor(83, 20);
  display.print("ADC:");
  display.print(latestEcgAdc);

  uint16_t samples[HISTORY];
  const uint16_t head = historyHead;

  for (int i = 0; i < HISTORY; ++i) {
    samples[i] = ecgHistory[(head + i) % HISTORY];
  }

  uint16_t low = 4095;
  uint16_t high = 0;

  for (int i = 0; i < HISTORY; ++i) {
    if (samples[i] < low) low = samples[i];
    if (samples[i] > high) high = samples[i];
  }

  if (high - low < 10) {
    low = (low > 5) ? low - 5 : 0;
    high = (high < 4090) ? high + 5 : 4095;
  }

  if (ecgLeadsConnected) {
    for (int x = 1; x < HISTORY; ++x) {
      int y0 = 62 - (int)((uint32_t)(samples[x - 1] - low) * 27 / (high - low));
      int y1 = 62 - (int)((uint32_t)(samples[x] - low) * 27 / (high - low));
      display.drawLine(x - 1, y0, x, y1, SSD1306_WHITE);
    }
  } else {
    display.setCursor(28, 43);
    display.print("NO ECG SIGNAL");
  }

  display.display();
  xSemaphoreGive(i2cMutex);
}

void setup() {
  Serial.begin(115200);

  pinMode(LO_MINUS, INPUT);
  pinMode(LO_PLUS, INPUT);
  analogReadResolution(12);
  analogSetPinAttenuation(ECG_PIN, ADC_11db);

  i2cMutex = xSemaphoreCreateMutex();

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  oledReady = display.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  if (!oledReady) oledReady = display.begin(SSD1306_SWITCHCAPVCC, 0x3D);

  if (oledReady) {
    display.clearDisplay();
    display.setTextColor(SSD1306_WHITE);
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.println("ECG monitor starting");
    display.println("Connecting WiFi...");
    display.display();
  } else {
    Serial.println("OLED not found at 0x3C or 0x3D; check wiring");
  }

  ppgConnected = ppgSensor.begin(Wire, I2C_SPEED_FAST);
  if (ppgConnected) {
    ppgSensor.setup(0x3F, 1, 2, FS, 411, 16384);
  }

  Serial.println(ppgConnected
                   ? "MAX30102 found"
                   : "MAX30102 absent; ECG-only mode");

  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  lastWifiAttemptMs = millis();

  chunkQueue = xQueueCreate(8, sizeof(SampleChunk));

  xTaskCreatePinnedToCore(
    samplerTask,
    "ECG sampler",
    4096,
    nullptr,
    3,
    nullptr,
    1
  );
}

void loop() {
  if (WiFi.status() != WL_CONNECTED &&
      millis() - lastWifiAttemptMs > 10000) {
    lastWifiAttemptMs = millis();
    WiFi.reconnect();
  }

  SampleChunk chunk;
  if (xQueueReceive(chunkQueue, &chunk, 0) == pdTRUE) {
    sendChunk(chunk);
  }

  checkApi();
  drawDisplay();
}