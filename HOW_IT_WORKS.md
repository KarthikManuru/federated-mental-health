# How It Works: End-to-End System Explanation

This document explains exactly how the **Federated Learning Mental Health System** processes your data, trains the model, and makes key predictions.

## 1. The Dataset (`src/data/mental_health.csv`)
Everything starts with your real dataset. 
- **File**: `src/data/mental_health.csv`
- **Content**: It contains rows of user data with columns like `Age`, `Sleep_Hours`, `Work_Hours`, `Physical_Activity`, etc.
- **Target**: The column `Mental_Health_Condition` (Yes/No) is what we are trying to predict.

## 2. Data Preprocessing (The "Magic" Step)
The AI model (CNN-LSTM) requires complex 3D signals, but your data is simple 2D tabular text. We adapt it dynamically in `src/preprocessing.py`:

1.  **Loading**: We read your CSV file row-by-row.
2.  **Transformation for CNN**: 
    - The model expects a "signal" (like a heartbeat). 
    - We take a user's static features (e.g., Sleep=7.5) and **repeat/tile** them to create a synthetic signal array of length 128.
    - *Result*: A shape of `(128, 1)` that fits the Convolutional Network.
3.  **Transformation for LSTM**:
    - The model expects "time" (days).
    - We take the user's data and repeat it 30 times to simulate **30 days** of monitoring.
    - *Result*: A shape of `(30, 10)` that fits the LSTM Network.

## 3. The Federated Training Process
When you click **"Start Federated Training"** on the web dashboard, this happens:

1.  **Initialization**: The system initializes a global "Brain" (Neural Network) with random weights.
2.  **Client Simulation (Rounds 1-5)**:
    - The system splits your 800+ users into 3 groups (Clients).
    - **Client 1** takes Users 1-266 and trains a local copy of the model.
    - **Client 2** takes Users 267-532 and trains *their* local copy.
    - **Client 3** takes Users 533+ and trains *their* local copy.
    - *Note*: In a real scenario, these would be separate hospitals/phones. Here, we simulate it on your PC.
3.  **Aggregation (Privacy)**:
    - The clients send **only their learned patterns** (weights) to the server. They do NOT share the patient data.
    - The server averages these patterns to update the **Global Model**.
4.  **Live Accuracy Graph**:
    - After every round, the server tests the new Global Model on a portion of your real data.
    - The accuracy number (e.g., 85%) is sent to the dashboard graph instantly.
5.  **Saving**:
    - The final "smart" model is saved to `models/global_model.h5`.

## 4. The Web Prediction (Demo)
When you click **"Run Prediction"** on the dashboard:

1.  **Load Model**: The app loads the file `models/global_model.h5`.
2.  **Pick a Real Patient**:
    - The app opens your CSV file again.
    - It selects a **random row** (e.g., User ID #105).
    - It reads their real stats: *Age 28, Sleep 8.1, Work 69...*
3.  **Predict**:
    - It feeds this specific user's data into the trained model.
    - The model calculates a **Risk Score** (0.0 to 1.0) based on what it learned during training.
4.  **Display**:
    - If Score > 0.5: It shows **"High Risk"**.
    - If Score < 0.5: It shows **"Low Risk"**.

## Summary
- **Dynamic?** Yes. If you change the numbers in the CSV, the training accuracy and predictions will change.
- **Real Data?** Yes. Every prediction is based on a real row from your file.
- **End-to-End**: Raw CSV -> Preprocessing -> Federated Training -> Model File -> Web Prediction.
