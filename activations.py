import tensorflow as tf
import numpy as np

def gelu_approx(x):
    """This is a custom build of GELU activation function as a Python function gelu_approx(x) using TensorFlow operations.
        This was built for testing purposes only and can be compared to the tf built-in GELU activation function."""
    return 0.5 * x * (1 + tf.tanh(tf.sqrt(2 / np.pi) * (x + 0.044715 * tf.pow(x, 3))))
