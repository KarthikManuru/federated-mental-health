
import numpy as np
import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from .config import SEQ_LEN, N_FEATURES, IMG_Height, DATA_DIR

def generate_mock_data(num_samples=100):
    """
    Legacy mock data generator. Kept for fallback.
    """
    X_phys = np.random.rand(num_samples, IMG_Height, 1).astype(np.float32)
    X_beh = np.random.rand(num_samples, SEQ_LEN, N_FEATURES).astype(np.float32)
    y = np.random.randint(0, 2, size=(num_samples, 1)).astype(np.float32)
    return X_phys, X_beh, y

def load_real_data_csv():
    """
    Loads 'mental_health.csv' from src/data/ and processes it for the CNN-LSTM model.
    """
    csv_path = os.path.join(DATA_DIR, 'mental_health.csv')
    if not os.path.exists(csv_path):
        print(f"Error: Dataset not found at {csv_path}. Using Mock Data.")
        return None

    try:
        df = pd.read_csv(csv_path)
        
        # --- Preprocessing ---
        
        # 1. Target Encoding: Mental_Health_Condition (Yes/No -> 1/0)
        # Some rows might have 'None' or other values, we strictly look for 'Yes'
        y = df['Mental_Health_Condition'].apply(lambda x: 1 if str(x).lower() == 'yes' else 0).values
        
        # 2. Feature Selection
        # Numerical
        num_cols = ['Age', 'Sleep_Hours', 'Work_Hours', 'Physical_Activity_Hours']
        # Categorical to Numerical (Simple Mapping)
        cat_cols = ['Stress_Level', 'Severity']
        
        # Handle Categorical
        le = LabelEncoder()
        for col in cat_cols:
            if col in df.columns:
                 df[col] = df[col].astype(str)
                 df[col] = le.fit_transform(df[col])
            else:
                df[col] = 0 # Default if missing algorithmically
                
        # Combine Features
        # We need approx 10 features for N_FEATURES. Let's start with these 6 and pad.
        feature_data = df[num_cols + cat_cols].values
        
        # Normalize
        scaler = MinMaxScaler()
        feature_data = scaler.fit_transform(feature_data) # Shape (N, 6)
        
        num_samples = len(df)
        
        # 3. Reshaping for Architecture
        
        # CNN Input: Requirements (N, 128, 1)
        # We have 6 values per user. We will tile (repeat) them to fill 128.
        # 128 / 6 = 21.3 -> Repeat 22 times and slice
        X_phys = np.tile(feature_data, (1, 22)) # Shape (N, 132)
        X_phys = X_phys[:, :IMG_Height] # Crop to 128
        X_phys = X_phys.reshape(num_samples, IMG_Height, 1)
        
        # LSTM Input: Requirements (N, 30, 10)
        # We have 6 features. We pad to 10 features.
        # Then we repeat this row 30 times (Simulating 30 days of same state)
        
        # Pad features from 6 to 10
        pads = np.zeros((num_samples, N_FEATURES - feature_data.shape[1]))
        feats_10 = np.concatenate([feature_data, pads], axis=1) # Shape (N, 10)
        
        # Repeat for Sequence Length 30
        X_beh = np.tile(feats_10[:, np.newaxis, :], (1, SEQ_LEN, 1)) # Shape (N, 30, 10)
        
        print(f"Loaded Real Data: {num_samples} samples.")
        print(f"  CNN Input: {X_phys.shape}")
        print(f"  LSTM Input: {X_beh.shape}")
        
        return X_phys, X_beh, y.reshape(-1, 1)

    except Exception as e:
        print(f"Error loading CSV: {e}")
        return None

def load_data(client_id=0):
    """
    Load partitioned data for a client.
    """
    # Try loading real data
    data = load_real_data_csv()
    
    if data is None:
        return generate_mock_data(50)
        
    X_phys, X_beh, y = data
    
    # Partitioning logic (Simple split)
    # We split the dataset equally for clients
    # For demo, we just return a slice based on client_id
    # Assuming standard 3 clients
    
    total_samples = len(y)
    samples_per_client = total_samples // 3
    
    start = client_id * samples_per_client
    end = start + samples_per_client
    
    # Handle overflow or small datasets
    if start >= total_samples:
        start = 0
        end = total_samples
        
    return X_phys[start:end], X_beh[start:end], y[start:end]

def preprocess_data(X_phys, X_beh):
    return X_phys, X_beh
