
import numpy as np
import tensorflow as tf

def add_noise_to_weights(weights, noise_multiplier=0.1):
    """
    Adds Gaussian noise to model weights to simulate Differential Privacy.
    """
    noisy_weights = []
    for w in weights:
        noise = np.random.normal(0, noise_multiplier, w.shape)
        noisy_weights.append(w + noise)
    return noisy_weights

def clip_gradients(gradients, l2_norm_clip=1.0):
    """
    Clips gradients to l2_norm_clip to bound sensitivity.
    (This is a simplified simulation of DP-SGD).
    """
    # In a full DP-SGD implementation, this is done per-example.
    # Here we simulate it per-batch for demonstration.
    clipped_grads = []
    for g in gradients:
        if g is not None:
             clipped_grads.append(tf.clip_by_norm(g, l2_norm_clip))
        else:
             clipped_grads.append(g)
    return clipped_grads
