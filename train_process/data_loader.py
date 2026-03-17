import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_and_clean_data(csv_path):
    """
    Loads dataset, drops magnetometer columns, and ensures correct types.
    """
    print(f"Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # Drop magnetometer columns (mX, mY, mZ) as per plan
    cols_to_drop = ['mX', 'mY', 'mZ']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
    
    # Ensure sensor columns are numeric
    sensor_cols = ['aX', 'aY', 'aZ', 'gX', 'gY', 'gZ']
    for col in sensor_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.dropna()
    return df, sensor_cols

def create_windows(df, sensor_cols, window_size=50, stride=25):
    """
    Creates sliding windows from the dataframe.
    """
    X = []
    y = []
    
    data = df[sensor_cols].values
    labels = df['Result'].values
    
    num_samples = len(df)
    for start in range(0, num_samples - window_size + 1, stride):
        end = start + window_size
        window_data = data[start:end]
        window_labels = labels[start:end]
        
        # REMOVE STATIC OFFSET (Gravity/Bias)
        # Subtract mean of the window for each axis - makes it orientation independent
        window_data = window_data - np.mean(window_data, axis=0)
        
        # Labeling rule: 
        # 1 if tremor samples >= 60% of window, else 0. 
        if np.sum(window_labels) >= (0.6 * window_size):
            label = 1
        else:
            label = 0
            
        X.append(window_data)
        y.append(label)
        
    return np.array(X), np.array(y)

def split_data_chronological(X, y, train_ratio=0.7, val_ratio=0.15):
    """
    Splits data chronologically to preserve time-series integrity.
    Order: Train -> Val -> Test
    """
    n_samples = len(X)
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    
    X_train = X[:n_train]
    y_train = y[:n_train]
    
    X_val = X[n_train:n_train+n_val]
    y_val = y[n_train:n_train+n_val]
    
    X_test = X[n_train+n_val:]
    y_test = y[n_train+n_val:]
    
    print(f"Data Split Stats:")
    print(f"Train: {X_train.shape} - Class 1 ratio: {np.mean(y_train):.2f}")
    print(f"Val:   {X_val.shape}   - Class 1 ratio: {np.mean(y_val):.2f}")
    print(f"Test:  {X_test.shape}  - Class 1 ratio: {np.mean(y_test):.2f}")
    
    return X_train, y_train, X_val, y_val, X_test, y_test


def augment_windows(X, y, augmentation_factor=3, noise_level=0.02, scale_range=(0.9, 1.1)):
    """
    Augments training data with noise injection and scaling.
    
    Args:
        X: Input windows, shape (N, window_size, channels)
        y: Labels, shape (N,)
        augmentation_factor: How many augmented copies to create per original sample
        noise_level: Std of Gaussian noise as a fraction of data std
        scale_range: Min and max scaling factors
        
    Returns:
        X_aug, y_aug: Augmented data including originals
    """
    X_aug_list = [X]
    y_aug_list = [y]
    
    # Compute global std for noise scaling
    global_std = np.std(X)
    
    for _ in range(augmentation_factor):
        # 1. Noise Injection
        noise = np.random.normal(0, noise_level * global_std, X.shape)
        X_noisy = X + noise
        
        # 2. Random Scaling
        scales = np.random.uniform(scale_range[0], scale_range[1], size=(len(X), 1, 1))
        X_scaled = X_noisy * scales
        
        X_aug_list.append(X_scaled.astype(np.float32))
        y_aug_list.append(y)
    
    X_aug = np.concatenate(X_aug_list, axis=0)
    y_aug = np.concatenate(y_aug_list, axis=0)
    
    # Shuffle the augmented data
    indices = np.random.permutation(len(X_aug))
    X_aug = X_aug[indices]
    y_aug = y_aug[indices]
    
    print(f"Augmented data: {X.shape} -> {X_aug.shape}")
    return X_aug, y_aug
