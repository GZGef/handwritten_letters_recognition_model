"""
Data loading and preprocessing module for handwritten letters dataset.
"""

import numpy as np
import gdown
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import OneHotEncoder
from typing import Tuple, Dict, Any

from src.config import (
    DATASET_ID,
    DOWNLOAD_URL,
    TEST_SIZE,
    VALIDATION_SIZE,
    RANDOM_SEED,
    NUM_CLASSES,
    WORD_DICT
)


class DataLoader:
    """Handles loading and preprocessing of handwritten letters dataset."""

    def __init__(self):
        """Initialize the data loader with random seed for reproducibility."""
        np.random.seed(RANDOM_SEED)

    def download_dataset(self) -> np.ndarray:
        """
        Download dataset from Google Drive.

        Returns:
            np.ndarray: Loaded dataset as numpy array.
        """
        print("Downloading dataset...")
        try:
            # Download using gdown
            gdown.download(DOWNLOAD_URL, quiet=False)
            
            # Load the dataset
            dataset = np.loadtxt(DOWNLOAD_URL, delimiter=',')
            print(f"Dataset loaded successfully: {dataset.shape}")
            return dataset
        except Exception as e:
            raise RuntimeError(f"Failed to download dataset: {e}")

    def preprocess_data(self, dataset: np.ndarray) -> Dict[str, Any]:
        """
        Preprocess the dataset for training.

        Args:
            dataset: Raw dataset from CSV.

        Returns:
            Dict containing preprocessed data and metadata.
        """
        # Extract features and labels
        X = dataset[:, 1:785]  # Pixel values (784 columns)
        Y = dataset[:, 0]      # Labels (first column)

        # Split data: train + validation, test
        x_temp, x_test, y_temp, y_test = train_test_split(
            X, Y,
            test_size=TEST_SIZE,
            shuffle=True,
            random_state=RANDOM_SEED
        )

        # Split train + validation into train and validation
        x_train, x_val, y_train, y_val = train_test_split(
            x_temp, y_temp,
            test_size=VALIDATION_SIZE,
            shuffle=True,
            random_state=RANDOM_SEED
        )

        # Normalize pixel values to [0, 1]
        x_train = x_train.astype('float32') / 255.0
        x_val = x_val.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0

        # Convert labels to float32
        y_train = y_train.astype('float32')
        y_val = y_val.astype('float32')
        y_test = y_test.astype('float32')

        # One-hot encode labels
        y_train_encoded = self._one_hot_encode(y_train)
        y_val_encoded = self._one_hot_encode(y_val)
        y_test_encoded = self._one_hot_encode(y_test)

        # Compute class weights for balanced training
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        class_weights_dict = dict(zip(np.unique(y_train), class_weights))

        # Prepare metadata
        metadata = {
            'x_train': x_train,
            'x_val': x_val,
            'x_test': x_test,
            'y_train': y_train_encoded,
            'y_val': y_val_encoded,
            'y_test': y_test_encoded,
            'y_train_raw': y_train,
            'y_val_raw': y_val,
            'y_test_raw': y_test,
            'class_weights': class_weights_dict,
            'num_classes': NUM_CLASSES,
            'input_shape': x_train.shape[1],
            'word_dict': WORD_DICT,
            'train_size': len(x_train),
            'val_size': len(x_val),
            'test_size': len(x_test)
        }

        return metadata

    def _one_hot_encode(self, labels: np.ndarray) -> np.ndarray:
        """
        One-hot encode labels.

        Args:
            labels: Array of class labels.

        Returns:
            np.ndarray: One-hot encoded labels.
        """
        # Create one-hot encoder
        encoder = OneHotEncoder(sparse_output=False, categories=[list(range(NUM_CLASSES))])
        
        # Reshape labels for encoder
        labels_reshaped = labels.reshape(-1, 1)
        
        # Fit and transform
        encoder.fit(labels_reshaped)
        encoded = encoder.transform(labels_reshaped)
        
        return encoded

    def get_data_summary(self, metadata: Dict[str, Any]) -> str:
        """
        Get summary of the dataset.

        Args:
            metadata: Preprocessed data metadata.

        Returns:
            str: Formatted summary string.
        """
        summary = f"""
        Dataset Summary
        ===============
        Total samples: {metadata['train_size'] + metadata['val_size'] + metadata['test_size']}
        Training samples: {metadata['train_size']}
        Validation samples: {metadata['val_size']}
        Test samples: {metadata['test_size']}
        Number of classes: {metadata['num_classes']}
        Input features: {metadata['input_shape']}
        Class distribution: Balanced (using class weights)
        """
        return summary