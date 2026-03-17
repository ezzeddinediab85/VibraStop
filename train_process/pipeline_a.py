import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

def extract_features(windows):
    """
    Extracts statistical features for each window.
    Input shape: (N, W, 6) -> (N, Features)
    Six axes: aX, aY, aZ, gX, gY, gZ
    """
    features = []
    
    for window in windows:
        # window shape: (50, 6)
        # Features per axis: Mean, Std, RMS, Min, Max
        # Cross-axis: Acc Mag Mean, Gyro Mag Mean
        
        feat_row = []
        
        # Per axis stats
        for axis_idx in range(6):
            axis_data = window[:, axis_idx]
            feat_row.append(np.mean(axis_data))
            feat_row.append(np.std(axis_data))
            feat_row.append(np.sqrt(np.mean(axis_data**2))) # RMS
            feat_row.append(np.max(axis_data) - np.min(axis_data)) # Peak-to-Peak
            
            # Zero Crossing Rate (centered)
            centered = axis_data - np.mean(axis_data)
            zcr = ((centered[:-1] * centered[1:]) < 0).sum()
            feat_row.append(zcr)

        # Vector Magnitudes
        # Accel: cols 0,1,2
        acc_mag = np.sqrt(np.sum(window[:, 0:3]**2, axis=1))
        feat_row.append(np.mean(acc_mag))
        feat_row.append(np.std(acc_mag))
        
        # Gyro: cols 3,4,5
        gyro_mag = np.sqrt(np.sum(window[:, 3:6]**2, axis=1))
        feat_row.append(np.mean(gyro_mag))
        feat_row.append(np.std(gyro_mag))
        
        features.append(feat_row)
        
    return np.array(features)

def create_model(input_dim):
    # Tiny Dense Model
    model = Sequential([
        Dense(16, activation='relu', input_shape=(input_dim,)),
        Dropout(0.2),
        Dense(8, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model
