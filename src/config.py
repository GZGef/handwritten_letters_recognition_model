"""
Конфигурационный модуль для модели распознавания рукописных букв.
"""

import os

# Конфигурация набора данных
DATASET_ID = "1F2BSo9VarkOo_ahkKfeS4KiGYN7QRYAZ"
DOWNLOAD_URL = f"https://drive.google.com/uc?id={DATASET_ID}"

# Конфигурация модели
NUM_CLASSES = 26  # Буквы A-Z
INPUT_SHAPE = (784,)  # 28x28 изображения в плоском виде
IMAGE_SIZE = (28, 28)

# Конфигурация обучения
DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 128
LEARNING_RATE = 5e-4

# Конфигурация разделения данных
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.25

# Случайное семя для воспроизводимости
RANDOM_SEED = 42

# Словарь соответствия букв
WORD_DICT = {
    0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F',
    6: 'G', 7: 'H', 8: 'I', 9: 'J', 10: 'K', 11: 'L',
    12: 'M', 13: 'N', 14: 'O', 15: 'P', 16: 'Q', 17: 'R',
    18: 'S', 19: 'T', 20: 'U', 21: 'V', 22: 'W', 23: 'X',
    24: 'Y', 25: 'Z'
}

# Поддерживаемые форматы изображений для предсказания
SUPPORTED_IMAGE_FORMATS = ["png", "jpg", "jpeg"]

# Переменные окружения
os.environ["KERAS_BACKEND"] = "tensorflow"
