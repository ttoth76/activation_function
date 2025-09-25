from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras import regularizers

class SparseAutoencoder:
    def __init__(self, input_dim=28, encoding_dims=[256, 128],
                 dropout_rate=0.2, l1_sparsity=1e-5, activation=None):
        self.input_dim = input_dim
        self.encoding_dims = encoding_dims
        self.dropout_rate = dropout_rate
        self.l1_sparsity = l1_sparsity
        self.activation = activation
        self.model = None

    def build(self):
        input_layer = Input(shape=(self.input_dim,), name="input")
        
        x = input_layer
        for i, dim in enumerate(self.encoding_dims):
            if i == len(self.encoding_dims) - 1:
                x = Dense(dim, activation=self.activation,
                          activity_regularizer=regularizers.l1(self.l1_sparsity),
                          name="bottleneck")(x)
            else:
                x = Dense(dim, activation=self.activation)(x)
                x = Dropout(self.dropout_rate)(x)

        for dim in reversed(self.encoding_dims[:-1]):
            x = Dense(dim, activation=self.activation)(x)
            x = Dropout(self.dropout_rate)(x)
        
        output_layer = Dense(self.input_dim, activation="sigmoid", name="output")(x)
        
        self.model = Model(inputs=input_layer, outputs=output_layer, name="SparseAutoencoder")

    def compile(self, optimizer="adam", loss="mse"):
        if self.model is None:
            raise ValueError("Model has not been built. Call build() first.")
        self.model.compile(optimizer=optimizer, loss=loss)

    def summary(self):
        if self.model is None:
            raise ValueError("Model has not been built. Call build() first.")
        self.model.summary()

    def train(self, X, epochs=20, batch_size=128, validation_split=0.1):
        if self.model is None:
            raise ValueError("Model has not been built. Call build() first.")
        return self.model.fit(X, X, epochs=epochs, batch_size=batch_size, validation_split=validation_split)
