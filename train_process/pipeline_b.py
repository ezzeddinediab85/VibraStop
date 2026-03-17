import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, GlobalAveragePooling1D, Dense, Dropout, 
    BatchNormalization, Input
)
from tensorflow.keras.regularizers import l2

def create_model(input_shape):
    """
    Deep 1D CNN for tremor detection.
    Designed for high accuracy and precision on both classes.
    Input shape: (50, 6) - 50 timesteps, 6 sensor channels
    """
    model = Sequential([
        # Input
        Input(shape=input_shape),
        
        # Block 1
        Conv1D(32, kernel_size=3, activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        Conv1D(32, kernel_size=3, activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.25),
        
        # Block 2
        Conv1D(64, kernel_size=3, activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        Conv1D(64, kernel_size=3, activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        Dropout(0.3),
        
        # Block 3
        Conv1D(128, kernel_size=3, activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        Conv1D(128, kernel_size=3, activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        GlobalAveragePooling1D(),
        Dropout(0.4),
        
        # Dense Head
        Dense(64, activation='relu', kernel_regularizer=l2(1e-4)),
        BatchNormalization(),
        Dropout(0.5),
        Dense(32, activation='relu', kernel_regularizer=l2(1e-4)),
        Dense(1, activation='sigmoid')
    ])
    
    # Use Adam with a slightly lower learning rate for stability
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])
    return model
