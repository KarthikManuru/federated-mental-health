
import numpy as np
import tensorflow as tf
from .models import create_model
from .preprocessing import load_data
from .privacy import add_noise_to_weights
from .config import ROUNDS, NUM_CLIENTS, EPOCHS

# Global list to store metrics for the web dashboard
TRAINING_METRICS = []

def weighted_average_weights(weights, data_sizes):
    """
    Computes the weighted average of weights from multiple clients.
    """
    new_weights = list()
    total_data_count = sum(data_sizes)
    
    for weights_list_tuple in zip(*weights):
        weighted_sum = np.zeros_like(weights_list_tuple[0])
        for i, weight in enumerate(weights_list_tuple):
            weighted_sum += weight * data_sizes[i]
        new_weights.append(weighted_sum / total_data_count)
    return new_weights

def train_federated():
    """
    Main Federated Learning Loop.
    """
    print("Starting Federated Learning Simulation...")
    
    # 1. Initialize Global Model
    global_model = create_model()
    global_weights = global_model.get_weights()
    
    # Clear previous metrics
    TRAINING_METRICS.clear()

    for round_num in range(1, ROUNDS + 1):
        print(f"\n--- Round {round_num}/{ROUNDS} ---")
        local_weights = []
        local_data_sizes = []
        local_accuracies = []
        
        # 2. Simulate Client Training
        for client_id in range(NUM_CLIENTS):
            print(f"  Training Client {client_id+1}...")
            
            # Load Client Data
            X_phys, X_beh, y = load_data(client_id)
            data_size = len(y)
            local_data_sizes.append(data_size)
            
            # Initialize local model with global weights
            local_model = create_model()
            local_model.set_weights(global_weights)
            
            # Train Local Model
            history = local_model.fit(
                [X_phys, X_beh], y,
                epochs=EPOCHS,
                batch_size=16,
                verbose=0
            )
            
            # Record Local Accuracy (last epoch)
            acc = history.history['accuracy'][-1]
            local_accuracies.append(acc)
            
            # Get Updated Weights
            weights = local_model.get_weights()
            
            # Privacy: Add Noise (DP)
            weights = add_noise_to_weights(weights, noise_multiplier=0.01)
            
            local_weights.append(weights)
        
        # 3. Server Aggregation (Secure Aggregation Simulation)
        # Average the weights
        global_weights = weighted_average_weights(local_weights, local_data_sizes)
        
        # Update Global Model
        global_model.set_weights(global_weights)
        
        # Evaluate Global Model (using a validation set, here just reusing a mock client for demo)
        # In real life, use a separate test set held by the server or a specific validation client
        X_test_phys, X_test_beh, y_test = load_data(client_id=0) # Mock test data
        loss, accuracy = global_model.evaluate([X_test_phys, X_test_beh], y_test, verbose=0)
        
        print(f"  Round {round_num} Global Accuracy: {accuracy:.4f}")
        
        # Log Metrics
        TRAINING_METRICS.append({
            'round': round_num,
            'accuracy': float(accuracy),
            'loss': float(loss)
        })

    print("\nFederated Training Complete!")
    # Save the global model
    import os
    from .config import MODEL_DIR
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
    
    save_path = os.path.join(MODEL_DIR, 'global_model.h5')
    global_model.save(save_path)
    print(f"Global model saved to {save_path}")

if __name__ == "__main__":
    train_federated()
