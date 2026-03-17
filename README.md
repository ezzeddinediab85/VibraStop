# ESP32 Tremor Classification Model

This project implements a tiny ML model to detect hand tremors using an ESP32 and MPU6050 IMU.

## Project Structure

- `train_process/`: Python modules for data loading, feature engineering, and model definition.
- `arduino/tremor_inference/`: ESP32 Arduino sketch for inference.
- `models/`: Generated TFLite models and C header files.
- `train_tremor_model.py`: Main script to train and export the model.
- `eda.py`: Exploratory Data Analysis script.

## How to Train

1. **Install Dependencies**:
   ```bash
   pip install pandas numpy tensorflow scikit-learn
   ```

2. **Run Training**:
   ```bash
   python train_tremor_model.py
   ```
   This will:
   - Load `Dataset.csv`.
   - Train two pipelines (Feature-based and CNN).
   - Select the best model under 25KB.
   - Export `models/model_data.h` and `models/norm_params_*.json`.

## Pipelines

### Pipeline A: Hand-crafted Features
- **Input**: 50Hz window (1 sec).
- **Features**: Mean, Std, RMS, Peak-to-Peak, Zero-Crossing Rate, Signal Magnitude.
- **Model**: Tiny Dense Network (16 -> 8 -> 1).
- **Pros**: Robust, very low latency.

### Pipeline B: 1D CNN
- **Input**: Raw 6-axis signal (50x6).
- **Model**: 2-layer 1D CNN + Global Avg Pooling.
- **Pros**: Learns temporal patterns automatically.

### Arduino Libraries Required
You must install the following libraries via the Arduino Library Manager (Sketch -> Include Library -> Manage Libraries...):

1. **TensorFlowLite_ESP32**
   - **Search for:** `TensorFlowLite_ESP32`
   - **Author:** `Tanmay` or `Christian` (Look for the one compatible with ESP32)
   - *Note*: If you can't find it in the manager, you may need to install it as a ZIP or use the official `Arduino_TensorFlowLite` if running on a board that supports it, but for ESP32 specifically, the `TensorFlowLite_ESP32` port is often recommended.
   - **Alternative**: `Arduino_TensorFlowLite` (by TensorFlow Authors) - check if it compiles for your specific ESP32 board definition.

2. **MPU6050_light**
   - **Search for:** `MPU6050_light`
   - **Author:** `rfetick`
   - **Purpose**: Easy-to-use library for getting calibrated Accel/Gyro data.

### Integration Steps
1. Open `arduino/tremor_inference/tremor_inference.ino` in Arduino IDE.
5. **IMPORTANT**: Update the normalization parameters in the sketch with values from `models/norm_params_*.json` generated during training.
6. Compile and upload.

## Results
(To be updated after training)
