
from flask import Flask, render_template, jsonify, request
import numpy as np
import tensorflow as tf
import os
import sys
import threading

# Ensure src module is visible
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.federated_train import train_federated, TRAINING_METRICS
from src.models import create_model
from src.config import MODEL_DIR, IMG_Height, SEQ_LEN, N_FEATURES

app = Flask(__name__)

# Global variables
is_training = False
cached_model = None

def get_model():
    """
    Loads the trained model if available, otherwise returns None.
    """
    global cached_model
    model_path = os.path.join(MODEL_DIR, 'global_model.h5')
    if os.path.exists(model_path):
        # We need to load it with custom objects if any, but our model is standard.
        # However, Keras loading can be tricky with threads. 
        # For simplicity, we create architecture and load weights.
        if cached_model is None:
            try:
                print(f"Loading model from {model_path}...")
                model = create_model()
                model.load_weights(model_path)
                cached_model = model
            except Exception as e:
                print(f"Error loading model: {e}")
                return None
        return cached_model
    return None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/train', methods=['POST'])
def start_training():
    global is_training
    if is_training:
        return jsonify({'status': 'error', 'message': 'Training already in progress'})
    
    def run_training():
        global is_training, cached_model
        is_training = True
        try:
            train_federated()
            # Invalidate cache so we reload the new model next time
            cached_model = None 
        except Exception as e:
            print(f"Training failed: {e}")
        finally:
            is_training = False
            
    thread = threading.Thread(target=run_training)
    thread.start()
    
    return jsonify({'status': 'success', 'message': 'Training started'})

@app.route('/api/status', methods=['GET'])
def get_status():
    return jsonify({
        'is_training': is_training,
        'metrics': TRAINING_METRICS
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Selects a RANDOM REAL PATIENT from the dataset and predicts their risk.
    """
    model = get_model()
    
    # Load Real Data to pick a sample
    # In a production app, you would pass specific values from a form.
    # Here, for the "Demo", we randomly pick one of your 800+ users to simulate a diagnosis.
    from src.preprocessing import load_real_data_csv
    data = load_real_data_csv()
    
    if data:
        X_phys_all, X_beh_all, y_all = data
        # Pick random index
        idx = np.random.randint(0, len(y_all))
        
        # Select that patient's data (Add batch dimension)
        sample_phys = X_phys_all[idx:idx+1]
        sample_beh = X_beh_all[idx:idx+1]
        actual_label = int(y_all[idx][0])
        print(f"Sampling User ID {idx} (Actual: {actual_label})")
    else:
        # Fallback to random if data missing
        sample_phys = np.random.rand(1, IMG_Height, 1).astype(np.float32)
        sample_beh = np.random.rand(1, SEQ_LEN, N_FEATURES).astype(np.float32)
        actual_label = -1

    risk_score = 0.0
    prediction = "Uncertain"
    used_real_model = False

    if model:
        try:
            # Run Inference
            pred_prob = model.predict([sample_phys, sample_beh], verbose=0)
            risk_score = float(pred_prob[0][0])
            used_real_model = True
        except Exception as e:
            print(f"Prediction error: {e}")
            risk_score = np.random.random() # Fallback
    else:
        # Fallback if no model trained yet
        risk_score = np.random.random()

    # Logic: > 0.5 is High Risk
    prediction = "High Risk" if risk_score > 0.5 else "Low Risk"
    
    # Provide context in console
    print(f"Prediction Request: RealModel={used_real_model}, Score={risk_score:.4f}")

    return jsonify({
        'risk_score': risk_score,
        'prediction': prediction,
        'used_real_model': used_real_model,
        'actual_label': actual_label # Sending actual label for comparison if we wanted
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
