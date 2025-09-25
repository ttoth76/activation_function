import numpy as np
from activations import gelu_approx
from models import SparseAutoencoder

def main():
    X = np.random.rand(55000, 28)

    ae = SparseAutoencoder(input_dim=28, activation=gelu_approx)
    ae.build()
    ae.compile()
    ae.summary()
    print(f"Training SparseAutoencoder with activation function: {ae.activation.__name__}")
    ae.train(X, epochs=20, batch_size=128)

if __name__ == "__main__":
    main()
