"""
Neural network model for handwritten letters recognition.
"""

import numpy as np
from keras.models import Model, Sequential
from keras.layers import Input, Dense, Flatten, Activation, BatchNormalization, Dropout
from keras.optimizers import RMSprop, Adam
from keras.losses import CategoricalCrossentropy
from keras.callbacks import EarlyStopping, ModelCheckpoint
from typing import Dict, Any, Tuple, Optional

from src.config import (
    NUM_CLASSES,
    LEARNING_RATE,
    RANDOM_SEED
)


class LetterRecognitionModel:
    """Neural network model for handwritten letters recognition."""

    def __init__(self, input_shape: int, num_classes: int = NUM_CLASSES):
        """
        Initialize the model.

        Args:
            input_shape: Number of input features (784 for 28x28 images).
            num_classes: Number of output classes (26 for A-Z).
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None
        self.history = None
        np.random.seed(RANDOM_SEED)

    def build_model(
        self,
        hidden_layers: int = 2,
        neurons_per_layer: int = 64,
        activation: str = 'relu',
        output_activation: str = 'softmax'
    ) -> Model:
        """
        Build a neural network model with configurable architecture.

        Args:
            hidden_layers: Number of hidden layers.
            neurons_per_layer: Number of neurons in each hidden layer.
            activation: Activation function for hidden layers.
            output_activation: Activation function for output layer.

        Returns:
            Compiled Keras model.
        """
        # Input layer
        input_layer = Input(shape=(self.input_shape,))
        x = input_layer

        # Hidden layers
        for i in range(hidden_layers):
            x = Dense(neurons_per_layer, activation=activation, name=f'hidden_layer_{i+1}')(x)

        # Output layer
        output_layer = Dense(self.num_classes, activation=output_activation, name='output_layer')(x)

        # Create model
        self.model = Model(input_layer, output_layer)

        # Compile model
        self.model.compile(
            optimizer=RMSprop(learning_rate=LEARNING_RATE),
            loss=CategoricalCrossentropy(),
            metrics=['accuracy']
        )

        return self.model

    def build_custom_model(
        self,
        layer_configs: list,
        optimizer: str = 'rmsprop',
        learning_rate: float = LEARNING_RATE
    ) -> Model:
        """
        Build a custom neural network with specified layer configurations.

        Args:
            layer_configs: List of dictionaries with 'neurons' and 'activation' keys.
            optimizer: Optimizer name ('rmsprop' or 'adam').
            learning_rate: Learning rate for optimizer.

        Returns:
            Compiled Keras model.
        """
        input_layer = Input(shape=(self.input_shape,))
        x = input_layer

        for i, config in enumerate(layer_configs):
            x = Dense(
                config['neurons'],
                activation=config.get('activation', 'relu'),
                name=f'hidden_layer_{i+1}'
            )(x)

        output_layer = Dense(self.num_classes, activation='softmax', name='output_layer')(x)
        self.model = Model(input_layer, output_layer)

        # Select optimizer
        if optimizer.lower() == 'adam':
            opt = Adam(learning_rate=learning_rate)
        else:
            opt = RMSprop(learning_rate=learning_rate)

        self.model.compile(
            optimizer=opt,
            loss=CategoricalCrossentropy(),
            metrics=['accuracy']
        )

        return self.model

    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 10,
        batch_size: int = 128,
        class_weights: Optional[Dict[int, float]] = None,
        callbacks: Optional[list] = None,
        verbose: int = 1
    ) -> Any:
        """
        Train the model.

        Args:
            x_train: Training features.
            y_train: Training labels (one-hot encoded).
            x_val: Validation features.
            y_val: Validation labels (one-hot encoded).
            epochs: Number of training epochs.
            batch_size: Batch size for training.
            class_weights: Dictionary of class weights for imbalanced data.
            callbacks: List of Keras callbacks.
            verbose: Verbosity level.

        Returns:
            Training history object.
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        # Default callbacks if none provided
        if callbacks is None:
            callbacks = [
                EarlyStopping(
                    monitor='val_loss',
                    patience=5,
                    restore_best_weights=True,
                    verbose=verbose
                )
            ]

        self.history = self.model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weights,
            callbacks=callbacks,
            verbose=verbose
        )

        return self.history

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> Tuple[float, float]:
        """
        Evaluate the model on test data.

        Args:
            x_test: Test features.
            y_test: Test labels (one-hot encoded).

        Returns:
            Tuple of (loss, accuracy).
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        loss, accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        return loss, accuracy

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Make predictions on input data.

        Args:
            x: Input features.

        Returns:
            Predicted class probabilities.
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        return self.model.predict(x, verbose=0)

    def predict_class(self, x: np.ndarray) -> int:
        """
        Predict class label for a single sample.

        Args:
            x: Single input sample.

        Returns:
            Predicted class index.
        """
        predictions = self.predict(x)
        return np.argmax(predictions, axis=1)[0]

    def get_model_summary(self) -> str:
        """
        Get model architecture summary.

        Returns:
            Model summary as string.
        """
        if self.model is None:
            return "Model not built yet."

        string_list = []
        self.model.summary(print_fn=lambda x: string_list.append(x))
        return '\n'.join(string_list)

    def save_model(self, filepath: str) -> None:
        """
        Save the trained model.

        Args:
            filepath: Path to save the model.
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")

        self.model.save(filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath: str) -> None:
        """
        Load a trained model.

        Args:
            filepath: Path to the saved model.
        """
        from keras.models import load_model as keras_load_model
        self.model = keras_load_model(filepath)
        print(f"Model loaded from {filepath}")