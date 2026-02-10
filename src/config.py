import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Data is now inside src/data based on user placement
DATA_DIR = os.path.join(BASE_DIR, 'data') 
MODEL_DIR = os.path.join(BASE_DIR, '..', 'models')

# Hyperparameters
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
ROUNDS = 5  # Federated Learning Rounds
NUM_CLIENTS = 3  # Number of simulated clients

# Privacy
NOISE_MULTIPLIER = 0.5
L2_NORM_CLIP = 1.0

# Data Shapes
# Note: Real data is tabular. We will project it into these shapes 
# to maintain the requested CNN-LSTM architecture.
SEQ_LEN = 30  # LSTM time steps (Simulated from static data)
N_FEATURES = 10 # LSTM features (Padded/Selected from columns)
IMG_Height = 128 # CNN input height (Padded/Repeated from columns)
IMG_Width = 1 # CNN input width (1D signal)
