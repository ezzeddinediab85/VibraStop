/*
 * Tremor Classification Inference for ESP32
 * Uses TFLite Micro to classify tremor vs normal motion.
 * Based on working anti-vibration glove code.
 */

#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include <Wire.h>

// MPU6050 I2C Address and Registers (same as working code)
#define MPU6050_ADDR 0x68
#define PWR_MGMT_1 0x6B
#define ACCEL_XOUT_H 0x3B
#define GYRO_XOUT_H 0x43

// Motor Pin (GPIO23 as in your working code)
const int kMotorPin = 23;

// Settings
const int kWindowSize = 50;
const int kNumChannels = 6;
const int kInferenceThreshold = 200; // ms between inferences

// Globals
unsigned long lastInferenceTime = 0;
float inputBuffer[kWindowSize][kNumChannels];
int bufferIndex = 0;

// TFLM Globals
const int kTensorArenaSize = 32 * 1024;
uint8_t tensor_arena[kTensorArenaSize];
tflite::MicroInterpreter* interpreter = nullptr;
tflite::MicroErrorReporter* error_reporter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Initialize MPU6050 (same as your working code)
void initMPU6050() {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(PWR_MGMT_1);
  Wire.write(0); // Wake up
  Wire.endTransmission(true);
  delay(100);
}

// Read raw accelerometer data (same as your working code)
void readAccelerometer(int16_t* ax, int16_t* ay, int16_t* az) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(ACCEL_XOUT_H);
  Wire.endTransmission(false);
  Wire.requestFrom((int)MPU6050_ADDR, (int)6, (int)1);
  
  *ax = (Wire.read() << 8) | Wire.read();
  *ay = (Wire.read() << 8) | Wire.read();
  *az = (Wire.read() << 8) | Wire.read();iiezjezjjefeozfozeofkofefccoekd d kkdkooekodkkkefefekdokdopkzfkeozekokfkfefdjeijzfkezeeofkeeokefofkoekekfifk
}

// Read raw gyroscope data
void readGyroscope(int16_t* gx, int16_t* gy, int16_t* gz) {
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(GYRO_XOUT_H);
  Wire.endTransmission(false);
  Wire.requestFrom((int)MPU6050_ADDR, (int)6, (int)1);
  
  *gx = (Wire.read() << 8) | Wire.read();
  *gy = (Wire.read() << 8) | Wire.read();
  *gz = (Wire.read() << 8) | Wire.read();
}

void setup() {
  Serial.begin(115200);
  delay(2000);
  
  Serial.println("\n\n=== Tremor Detection System Starting ===");
  
  pinMode(kMotorPin, OUTPUT);
  digitalWrite(kMotorPin, LOW);
  
  // Blink motor to show we're alive
  Serial.println("Testing motor...");
  for(int i = 0; i < 3; i++) {
    digitalWrite(kMotorPin, HIGH);
    delay(200);
    digitalWrite(kMotorPin, LOW);
    delay(200);
  }
  Serial.println("Motor test done!");
  
  Wire.begin();
  Serial.println("I2C initialized");

  // Scan for I2C devices
  Serial.println("Scanning I2C bus...");
  int foundDevices = 0;
  for(byte address = 1; address < 127; address++) {
    Wire.beginTransmission(address);
    byte error = Wire.endTransmission();
    if (error == 0) {
      Serial.print("  Found device at 0x");
      Serial.println(address, HEX);
      foundDevices++;
    }
  }
  if (foundDevices == 0) {
    Serial.println("ERROR: No I2C devices found! Check wiring:");
    Serial.println("  SDA -> GPIO21");
    Serial.println("  SCL -> GPIO22");
    Serial.println("  VCC -> 3.3V");
    Serial.println("  GND -> GND");
  }

  // Check WHO_AM_I register (should return 0x68)
  Wire.beginTransmission(MPU6050_ADDR);
  Wire.write(0x75);  // WHO_AM_I register
  Wire.endTransmission(false);
  Wire.requestFrom((int)MPU6050_ADDR, (int)1, (int)1);
  byte whoami = Wire.read();
  Serial.print("MPU6050 WHO_AM_I: 0x");
  Serial.println(whoami, HEX);

  // MPU Setup (direct I2C like your working code)
  Serial.println("Connecting to MPU6050...");
  initMPU6050();
  
  // Test sensor read
  int16_t ax, ay, az;
  readAccelerometer(&ax, &ay, &az);
  Serial.print("Test read - aX=");
  Serial.print(ax);
  Serial.print(" aY=");
  Serial.print(ay);
  Serial.print(" aZ=");
  Serial.println(az);
  
  if (ax == 0 && ay == 0 && az == 0) {
    Serial.println("WARNING: Sensor returning zeros - check wiring!");
  }

  // TFLM Setup
  Serial.println("Setting up TensorFlow Lite...");
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  const tflite::Model* model = tflite::GetModel(model_data);
  if (model == nullptr) {
    Serial.println("ERROR: Failed to load model!");
    while(true) { delay(1000); }
  }
  Serial.println("Model loaded successfully");

  static tflite::AllOpsResolver resolver;
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  Serial.println("Allocating tensors...");
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    Serial.println("ERROR: AllocateTensors() failed!");
    while(true) { delay(1000); }
  }

  input = interpreter->input(0);
  output = interpreter->output(0);
  
  Serial.println("=== Setup Complete ===");
  Serial.print("Input tensor shape: ");
  Serial.print(input->dims->data[0]); Serial.print(" x ");
  Serial.print(input->dims->data[1]); Serial.print(" x ");
  Serial.println(input->dims->data[2]);
  Serial.print("Tensor arena used: ");
  Serial.print(interpreter->arena_used_bytes());
  Serial.println(" bytes");
  Serial.println("\nStarting inference loop...\n");
}

void loop() {
  static unsigned long lastSampleTime = 0;
  
  // 50Hz sampling (20ms)
  if (millis() - lastSampleTime >= 20) {
    lastSampleTime = millis();
    
    // Read RAW sensor data (same as your working code)
    int16_t ax, ay, az, gx, gy, gz;
    readAccelerometer(&ax, &ay, &az);
    readGyroscope(&gx, &gy, &gz);
    
    // Store raw values (these match training data format!)
    inputBuffer[bufferIndex][0] = (float)ax;
    inputBuffer[bufferIndex][1] = (float)ay;
    inputBuffer[bufferIndex][2] = (float)az;
    inputBuffer[bufferIndex][3] = (float)gx;
    inputBuffer[bufferIndex][4] = (float)gy;
    inputBuffer[bufferIndex][5] = (float)gz;
    
    bufferIndex = (bufferIndex + 1) % kWindowSize;
    
    // Check if sensor data is valid (not all zeros)
    bool sensorValid = (ax != 0 || ay != 0 || az != 0);
    if (!sensorValid) {
      static unsigned long lastWarning = 0;
      if (millis() - lastWarning > 2000) {
        Serial.println("WARNING: Sensor returning zeros! Check I2C wiring.");
        lastWarning = millis();
      }
      digitalWrite(kMotorPin, LOW);  // Safety: motor off when sensor invalid
      return;  // Skip inference
    }
    
    // Run inference periodically
    if (millis() - lastInferenceTime > kInferenceThreshold) {
      lastInferenceTime = millis();
      
      float input_scale = input->params.scale;
      int input_zero_point = input->params.zero_point;
      
      // Normalization Parameters (from NEW detrended training)
      const float kMean[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; // Means are 0 after detrending
      const float kStd[6] = {2929.8f, 3231.1f, 1855.8f, 3.92f, 891.56f, 3009.7f};
      
      // 1. Compute Window Means (Detrending)
      float windowMeans[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (int i = 0; i < kWindowSize; i++) {
        for (int c = 0; c < kNumChannels; c++) {
          windowMeans[c] += inputBuffer[i][c];
        }
      }
      for (int c = 0; c < kNumChannels; c++) {
        windowMeans[c] /= kWindowSize;
      }
      
      // 2. Copy, Detrend and Normalize data to input tensor
      for (int i = 0; i < kWindowSize; i++) {
        int idx = (bufferIndex + i) % kWindowSize;
        for (int c = 0; c < kNumChannels; c++) {
           float raw = inputBuffer[idx][c];
           float detrended = raw - windowMeans[c];
           float norm = (detrended - kMean[c]) / kStd[c];
           int8_t val = (int8_t)(norm / input_scale + input_zero_point);
           input->data.int8[i * kNumChannels + c] = val;
        }
      }
      
      // Run inference
      TfLiteStatus invoke_status = interpreter->Invoke();
      if (invoke_status != kTfLiteOk) {
        Serial.println("Invoke failed!");
        return;
      }
      
      // Get output
      int8_t out_val = output->data.int8[0];
      float prob = (out_val - output->params.zero_point) * output->params.scale;
      
      bool isTremor = (prob > 0.5);
      
      Serial.print("Tremor: ");
      Serial.print(prob);
      Serial.print(" -> ");
      Serial.println(isTremor ? "MOTOR ON" : "motor off");
      
      // Control motor (GPIO23)
      digitalWrite(kMotorPin, isTremor ? HIGH : LOW);
    }
  }
}
