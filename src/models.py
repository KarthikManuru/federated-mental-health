
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, LSTM, Dense, Flatten, Concatenate, Dropout, BatchNormalization
from tensorflow.keras.models import Model
from .config import SEQ_LEN, N_FEATURES, IMG_Height

def create_model():
    """
    Creates the CNN-LSTM Multimodal Model.
    """
    # --- CNN Branch for Physiological Data ---
    # Input shape: (128, 1)
    input_phys = Input(shape=(IMG_Height, 1), name='phys_input')
    x1 = Conv1D(filters=64, kernel_size=3, activation='relu')(input_phys)
    x1 = MaxPooling1D(pool_size=2)(x1)
    x1 = Conv1D(filters=32, kernel_size=3, activation='relu')(x1)
    x1 = MaxPooling1D(pool_size=2)(x1)
    x1 = Flatten()(x1)
    
    # --- LSTM Branch for Behavioral Data ---
    # Input shape: (30, 10)
    input_beh = Input(shape=(SEQ_LEN, N_FEATURES), name='beh_input')
    x2 = LSTM(64, return_sequences=True)(input_beh)
    x2 = LSTM(32)(x2)
    
    # --- Fusion Layer ---
    merged = Concatenate()([x1, x2])
    
    # --- Fully Connected Layers ---
    x = Dense(64, activation='relu')(merged)
    x = Dropout(0.3)(x)
    output = Dense(1, activation='sigmoid', name='output')(x)
    
    model = Model(inputs=[input_phys, input_beh], outputs=output)
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    return model
