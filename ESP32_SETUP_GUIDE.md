# ESP32 Tremor Detection - Complete Setup Guide

## Hardware Required
- **ESP32 DevKit** (ESP32-WROOM-32 or similar with ≥512KB SRAM)
- **MPU6050** IMU sensor
- **Vibration Motor** (optional, for haptic feedback)
- Jumper wires

## Wiring Diagram

```
ESP32          MPU6050
------         -------
3.3V    →      VCC
GND     →      GND
GPIO21  →      SDA
GPIO22  →      SCL

ESP32          Motor
------         -----
GPIO2   →      Motor + (via transistor/driver)
GND     →      Motor -
```

---

## Step 1: Install Arduino IDE

1. Download Arduino IDE from https://www.arduino.cc/en/software
2. Install and open Arduino IDE

---

## Step 2: Add ESP32 Board Support

1. Go to **File → Preferences**
2. In "Additional Board Manager URLs", add:
   ```
   https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
   ```
3. Go to **Tools → Board → Boards Manager**
4. Search for **"ESP32"** and install **"esp32 by Espressif Systems"**

---

## Step 3: Install Required Libraries

Go to **Sketch → Include Library → Manage Libraries** and install:

| Library | Author | Purpose |
|---------|--------|---------|
| **TensorFlowLite_ESP32** | TensorFlow | TFLite Micro runtime |
| **MPU6050_light** | rfetick | IMU sensor driver |

> ⚠️ **Important**: If TensorFlowLite_ESP32 is not available, install via ZIP:
> 1. Download from: https://github.com/tanakamasayuki/Arduino_TensorFlowLite_ESP32
> 2. Go to **Sketch → Include Library → Add .ZIP Library**

---

## Step 4: Copy Model File

The trained model is already exported to `model_data.h`. 

**Copy this file to the Arduino sketch folder:**

```
FROM: VibraStop/models/model_data.h
TO:   VibraStop/arduino/tremor_inference/model_data.h
```

> ✅ This has already been done for you. The file is in place.

---

## Step 5: Open and Configure the Sketch

1. Open **`VibraStop/arduino/tremor_inference/tremor_inference.ino`** in Arduino IDE

2. Select your board: **Tools → Board → ESP32 Dev Module**

3. Select port: **Tools → Port → (your ESP32 COM port)**

4. Configure settings:
   - **Partition Scheme**: "Huge APP (3MB No OTA/1MB SPIFFS)"
   - **PSRAM**: "Disabled" (unless your board has PSRAM)

---

## Step 6: Upload the Code

1. Click the **Upload** button (→ arrow)
2. Wait for compilation and upload
3. Open **Serial Monitor** (Tools → Serial Monitor) at **115200 baud**

---

## Step 7: Verify Operation

You should see in Serial Monitor:
```
MPU6050 status: 0
Calibrating...
Done!
Input tensor shape: 1 x 50 x 6
Tremor Probability: 0.12
Tremor Probability: 0.08
...
```

When tremor is detected (probability > 0.5), the motor on GPIO2 will activate.

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "Model schema version mismatch" | Update TensorFlowLite_ESP32 library |
| "AllocateTensors() failed" | Model too large. Use board with more RAM |
| Compilation error on `#include` | Missing library. Install from Step 3 |
| No sensor readings | Check wiring, I2C address (default 0x68) |

---

## File Structure

```
VibraStop/
├── arduino/
│   └── tremor_inference/
│       ├── tremor_inference.ino   ← Main Arduino sketch
│       └── model_data.h           ← Trained model (copy from models/)
├── models/
│   ├── model_data.h               ← Generated model header
│   ├── model_b.keras              ← Keras model
│   ├── model_b_int8.tflite        ← Quantized TFLite model
│   └── norm_params_b.json         ← Normalization parameters
└── train_tremor_model.py          ← Training script
```

---

## Re-training the Model

If you collect new data, re-run:
```bash
python train_tremor_model.py
```

Then copy the new `models/model_data.h` to the Arduino folder and re-upload.
