
# Federated Learning for Mental Health Prediction

This project implements a privacy-preserving Federated Learning framework for mental health diagnostics using multimodal data (CNN-LSTM).

## Features
- **Multimodal AI**: Combines Physiological (CNN) and Behavioral (LSTM) data.
- **Federated Learning**: SIMULATED environment where data remains on local clients.
- **Privacy**: Differential Privacy (Noise Addition) and Gradient Clipping.
- **Web Dashboard**: Real-time visualization of training progress and global model accuracy.

## Prerequisites
- Python 3.8+
- VS Code

## Setup

1.  **Create a Virtual Environment** (Optional but recommended):
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Dataset (Important)
This project comes with a **Mock Data Generator** enabled by default so you can run it immediately.
To use real data:
1.  Download the datasets from Kaggle:
    - [Behavioral Multimodal Subset](https://www.kaggle.com/datasets/sumeetguptaisi/behavioral-multimodal-subset)
    - [Mental Health Dataset](https://www.kaggle.com/datasets/bhadramohit/mental-health-dataset)
2.  Place the CSV files in the `data/` folder.
3.  Modify `src/preprocessing.py` to load these CSVs instead of `generate_mock_data`.

## How to Run

1.  **Start the Web Application**:
    ```bash
    python web/app.py
    ```
2.  **Open the Dashboard**:
    - Go to `http://127.0.0.1:5000` in your browser.
3.  **Run Simulation**:
    - Click **"Start Federated Training"** on the dashboard.
    - Put the dashboard and the terminal side-by-side to see the logs!

## Project Structure
- `src/`: Core AI logic (Models, Federated Loop, Privacy).
- `web/`: Flask Web Spp (Backend & Frontend).
- `data/`: Folder for datasets.

