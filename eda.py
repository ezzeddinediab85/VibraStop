import pandas as pd
import numpy as np

DATASET_PATH = r"C:\Users\ezzed\.gemini\antigravity\scratch\VibraStop\Dataset.csv"

def analyze_dataset():
    print(f"Loading dataset from {DATASET_PATH}...")
    try:
        df = pd.read_csv(DATASET_PATH)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # 1. Confirm columns
    expected_cols = ['aX', 'aY', 'aZ', 'gX', 'gY', 'gZ', 'mX', 'mY', 'mZ', 'Result']
    print(f"\nColumns: {list(df.columns)}")
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        print(f"WARNING: Missing columns: {missing_cols}")
    
    # 2. Shape and dtypes
    print(f"\nShape: {df.shape}")
    print("\nData Types:")
    print(df.dtypes)

    # 3. Label distribution
    if 'Result' in df.columns:
        print("\nLabel Distribution:")
        print(df['Result'].value_counts(normalize=True))
        print(df['Result'].value_counts())
    
    # 4. Basic stats
    print("\nBasic Stats (Min/Max/Mean/Std):")
    print(df.describe().T[['min', 'max', 'mean', 'std']])

    # 5. Data quality checks
    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nConstant Columns:")
    constant_cols = [c for c in df.columns if df[c].nunique() <= 1]
    print(constant_cols)
    
    # Check specifically for the mY, mZ = -1 hint
    if 'mY' in df.columns:
        print(f"\nmY unique values: {df['mY'].unique()}")
    if 'mZ' in df.columns:
        print(f"mZ unique values: {df['mZ'].unique()}")

    # Outliers (simple Z-score check for sensor data)
    sensor_cols = [c for c in df.columns if c != 'Result']
    print("\nPotential Outliers (Z-score > 5):")
    for col in sensor_cols:
        if col in constant_cols: continue
        if not np.issubdtype(df[col].dtype, np.number): continue
        
        z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
        outliers = np.sum(z_scores > 5)
        if outliers > 0:
            print(f"{col}: {outliers} samples ({outliers/len(df)*100:.2f}%)")

if __name__ == "__main__":
    analyze_dataset()
