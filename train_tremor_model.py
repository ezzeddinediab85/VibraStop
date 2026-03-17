import os
import json
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

# Import modules
from train_process import data_loader, pipeline_a, pipeline_b

# Configuration
DATASET_PATH = r"C:\Users\ezzed\.gemini\antigravity\scratch\VibraStop\Dataset.csv"
WINDOW_SIZE = 50
STRIDE = 25
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

def representative_data_gen(X_train):
    """Generator for quantization."""
    # X_train is float32
    for input_value in tf.data.Dataset.from_tensor_slices(X_train).batch(1).take(100):
        yield [input_value]

def convert_to_tflite(model, model_name, X_train):
    """Converts model to TFLite (float and int8)."""
    # 1. Float Model
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()
    float_path = os.path.join(MODEL_DIR, f"{model_name}_float.tflite")
    with open(float_path, "wb") as f:
        f.write(tflite_model)
    print(f"Saved float model: {float_path} ({len(tflite_model)} bytes)")
    
    # 2. Int8 Quantization
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    
    # Create a generator closure
    def gen():
        for i in range(min(100, len(X_train))):
            yield [X_train[i:i+1].astype(np.float32)]
            
    converter.representative_dataset = gen
    
    # Ensure full integer quantization for TFLM
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    tflite_quant_model = converter.convert()
    quant_path = os.path.join(MODEL_DIR, f"{model_name}_int8.tflite")
    with open(quant_path, "wb") as f:
        f.write(tflite_quant_model)
    print(f"Saved int8 model: {quant_path} ({len(tflite_quant_model)} bytes)")
    
    return quant_path, tflite_quant_model

def save_c_array(tflite_content, filename="model_data.h", var_name="g_tremor_model"):
    """Saves TFLite content as a C header file."""
    c_path = os.path.join(MODEL_DIR, filename)
    
    hex_array = ", ".join([f"0x{b:02x}" for b in tflite_content])
    
    c_code = f"""
#ifndef TENSORFLOW_LITE_MICRO_MODELS_MODEL_DATA_H_
#define TENSORFLOW_LITE_MICRO_MODELS_MODEL_DATA_H_

extern const unsigned char {var_name}[];
extern const int {var_name}_len;

#endif  // TENSORFLOW_LITE_MICRO_MODELS_MODEL_DATA_H_
"""
    
    c_source = f"""
#include "model_data.h"

const unsigned char {var_name}[] = {{
  {hex_array}
}};
const int {var_name}_len = {len(tflite_content)};
"""
    
    # Saving both header and source for convenience, or just header usually
    with open(c_path, "w") as f:
        f.write(c_code + "\n" + c_source) # Writing essentially a single file for Arduino
        
    # Standard Arduino practice: put the array in .h or .cpp. 
    # For now, let's create a proper .h and .cpp pair or just a .h with ID check.
    # Actually, let's rewrite to just be a header with the array defined (Arduino friendly).
    
    c_header_only = f"""
#ifndef TREMOR_MODEL_DATA_H_
#define TREMOR_MODEL_DATA_H_

const unsigned char model_data[] = {{
  {hex_array}
}};
const int model_data_len = {len(tflite_content)};

#endif
"""
    with open(c_path, "w") as f:
        f.write(c_header_only)
        
    print(f"Saved C array: {c_path}")

def run_pipeline_a(df, sensor_cols):
    print("\n=== Running Pipeline A: Hand-crafted Features ===")
    X_windows, y_windows = data_loader.create_windows(df, sensor_cols, WINDOW_SIZE, STRIDE)
    
    # Extract Features
    print(f"Extracting features for {len(X_windows)} windows...")
    X_features = pipeline_a.extract_features(X_windows)
    
    # Split
    X_train, y_train, X_val, y_val, X_test, y_test = data_loader.split_data_chronological(X_features, y_windows)
    
    # Normalize features (StandardScaler) - FIT ON TRAIN ONLY
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0) + 1e-8 # avoid div by zero
    
    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std
    X_test_norm = (X_test - mean) / std
    
    # Save normalization params for C++
    with open(os.path.join(MODEL_DIR, "norm_params_a.json"), "w") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist()}, f)
    
    # Train
    model = pipeline_a.create_model(input_dim=X_train_norm.shape[1])
    
    # Class weights
    from sklearn.utils import class_weight
    cw = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    cw_dict = {i: cw[i] for i in range(len(cw))}
    
    early_stop = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    history = model.fit(
        X_train_norm, y_train,
        validation_data=(X_val_norm, y_val),
        epochs=50,
        batch_size=32,
        class_weight=cw_dict,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Eval
    y_pred = (model.predict(X_test_norm) > 0.5).astype(int)
    print("\nPipeline A Report:")
    print(classification_report(y_test, y_pred))
    
    return model, X_train_norm

def run_pipeline_b(df, sensor_cols):
    print("\n=== Running Pipeline B: Deep 1D CNN ===")
    X_windows, y_windows = data_loader.create_windows(df, sensor_cols, WINDOW_SIZE, STRIDE)
    
    # Split
    X_train, y_train, X_val, y_val, X_test, y_test = data_loader.split_data_chronological(X_windows, y_windows)
    
    # Normalize raw data (Global scaler) - FIT ON TRAIN ONLY
    # shape: (N, 50, 6)
    train_flat = X_train.reshape(-1, 6)
    mean = np.mean(train_flat, axis=0)
    std = np.std(train_flat, axis=0) + 1e-8
    
    def normalize(X, m, s):
        return (X - m) / s
        
    X_train_norm = normalize(X_train, mean, std)
    X_val_norm = normalize(X_val, mean, std)
    X_test_norm = normalize(X_test, mean, std)
    
    with open(os.path.join(MODEL_DIR, "norm_params_b.json"), "w") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist()}, f)
    
    # Data Augmentation (on training set only)
    print("\nApplying data augmentation...")
    X_train_aug, y_train_aug = data_loader.augment_windows(
        X_train_norm, y_train, augmentation_factor=3, noise_level=0.03, scale_range=(0.85, 1.15)
    )
    
    # Class weights for balanced precision on both 0 and 1
    from sklearn.utils import class_weight
    cw = class_weight.compute_class_weight('balanced', classes=np.unique(y_train_aug), y=y_train_aug)
    cw_dict = {i: cw[i] for i in range(len(cw))}
    print(f"Class weights: {cw_dict}")

    # Train
    model = pipeline_b.create_model(input_shape=(WINDOW_SIZE, 6))
    model.summary()
    
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=15, restore_best_weights=True, verbose=1
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=1
    )
    
    history = model.fit(
        X_train_aug, y_train_aug,
        validation_data=(X_val_norm, y_val),
        epochs=100,
        batch_size=32,
        class_weight=cw_dict,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )
    
    # Eval
    y_pred_proba = model.predict(X_test_norm)
    y_pred = (y_pred_proba > 0.5).astype(int)
    print("\nPipeline B Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save the model for later use
    model.save(os.path.join(MODEL_DIR, "model_b.keras"))
    
    return model, X_train_norm

def main():
    # Load
    df, sensor_cols = data_loader.load_and_clean_data(DATASET_PATH)
    
    # Pipeline A
    model_a, X_train_a = run_pipeline_a(df, sensor_cols)
    quant_path_a, content_a = convert_to_tflite(model_a, "model_a", X_train_a)
    
    # Pipeline B
    model_b, X_train_b = run_pipeline_b(df, sensor_cols)
    quant_path_b, content_b = convert_to_tflite(model_b, "model_b", X_train_b)
    
    # Select best (heuristic: size vs accuracy). 
    # For now, let's output Model A as the primary C header because it's guaranteed small and efficient.
    # But if B is small enough, it's often better. 
    # Let's verify sizes.
    
    size_a = len(content_a)
    size_b = len(content_b)
    
    print(f"\nModel Sizes (Int8):")
    print(f"Model A: {size_a} bytes")
    print(f"Model B: {size_b} bytes")
    
    if size_a < 25000:
        print("Model A is valid.")
    
    # Defaulting to exporting Model A for the embedded code for simplicity of feature extraction in C
    # UNLESS features A are complex to code. They are medium complexity.
    # Pipeline B is actually simpler to code in C (just copy raw buffer).
    # Let's choose Pipeline B if accuracy is good and size < 25KB.
    
    # For this exercise, I'll export Model B (CNN) as "model_data.h" if it fits, else A.
    if size_b < 150000:
        print("Selected Pipeline B (CNN) for deployment.")
        save_c_array(content_b, "model_data.h", "g_tremor_model")
        with open(os.path.join(MODEL_DIR, "selected_pipeline.txt"), "w") as f: f.write("B")
    else:
        print("Selected Pipeline A (Dense) for deployment.")
        save_c_array(content_a, "model_data.h", "g_tremor_model")
        with open(os.path.join(MODEL_DIR, "selected_pipeline.txt"), "w") as f: f.write("A")

if __name__ == "__main__":
    main()
