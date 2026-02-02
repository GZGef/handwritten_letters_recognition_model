"""
Configuration module for handwritten letters recognition model.
"""

import os

# Dataset configuration
DATASET_ID = "1F2BSo9VarkOo_ahkKfeS4KiGYN7QRYAZ"
DOWNLOAD_URL = f"https://drive.google.com/uc?id={DATASET_ID}"

# Model configuration
NUM_CLASSES = 26  # Letters A-Z
INPUT_SHAPE = (784,)  # 28x28 flattened images
IMAGE_SIZE = (28, 28)

# Training configuration
DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 128
LEARNING_RATE = 5e-4

# Data split configuration
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.25

# Random seed for reproducibility
RANDOM_SEED = 42

# Word dictionary mapping
WORD_DICT = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F',
    6: 'G', 7: 'H', 8: 'I', 9: 'J', 10: 'K', 11: 'L',
    12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R',
    18: 'S', 19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X',
    24: 'Y', 25: 'Z'
}

# Supported image formats for prediction
SUPPORTED_IMAGE_FORMATS = ["png", "jpg", "jpeg"]

# Environment variables
os.environ["KERAS_BACKEND"] = "tensorflow"