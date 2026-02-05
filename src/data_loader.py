"""
Модуль загрузки и предобработки данных для набора данных рукописных букв.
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
    """Обрабатывает загрузку и предобработку набора данных рукописных букв."""

    def __init__(self):
        """Инициализация загрузчика данных со случайным семем для воспроизводимости."""
        np.random.seed(RANDOM_SEED)

    def download_dataset(self) -> np.ndarray:
        """
        Загрузка набора данных с Google Drive.

        Returns:
            np.ndarray: Загруженный набор данных в формате numpy array.
        """
        print("Загрузка набора данных...")
        try:
            # Загрузка с использованием gdown
            gdown.download(DOWNLOAD_URL, quiet=False)
            
            # Загрузка набора данных
            dataset = np.loadtxt(DOWNLOAD_URL, delimiter=',')
            print(f"Набор данных успешно загружен: {dataset.shape}")
            return dataset
        except Exception as e:
            raise RuntimeError(f"Ошибка загрузки набора данных: {e}")

    def preprocess_data(self, dataset: np.ndarray) -> Dict[str, Any]:
        """
        Предобработка набора данных для обучения.

        Args:
            dataset: Исходный набор данных в формате CSV.

        Returns:
            Dict: Словарь с предобработанными данными и метаданными.
        """
        # Извлечение признаков и меток
        X = dataset[:, 1:785]  # Значения пикселей (784 столбца)
        Y = dataset[:, 0]      # Метки (первый столбец)

        # Разделение данных: train + validation, test
        x_temp, x_test, y_temp, y_test = train_test_split(
            X, Y,
            test_size=TEST_SIZE,
            shuffle=True,
            random_state=RANDOM_SEED
        )

        # Разделение train + validation на train и validation
        x_train, x_val, y_train, y_val = train_test_split(
            x_temp, y_temp,
            test_size=VALIDATION_SIZE,
            shuffle=True,
            random_state=RANDOM_SEED
        )

        # Нормализация значений пикселей в диапазон [0, 1]
        x_train = x_train.astype('float32') / 255.0
        x_val = x_val.astype('float32') / 255.0
        x_test = x_test.astype('float32') / 255.0

        # Преобразование меток в float32
        y_train = y_train.astype('float32')
        y_val = y_val.astype('float32')
        y_test = y_test.astype('float32')

        # One-hot кодирование меток
        y_train_encoded = self._one_hot_encode(y_train)
        y_val_encoded = self._one_hot_encode(y_val)
        y_test_encoded = self._one_hot_encode(y_test)

        # Вычисление весов классов для сбалансированного обучения
        class_weights = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_train),
            y=y_train
        )
        class_weights_dict = dict(zip(np.unique(y_train), class_weights))

        # Подготовка метаданных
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
        One-hot кодирование меток.

        Args:
            labels: Массив меток классов.

        Returns:
            np.ndarray: One-hot закодированные метки.
        """
        # Создание one-hot кодировщика
        encoder = OneHotEncoder(sparse_output=False, categories=[list(range(NUM_CLASSES))])
        
        # Изменение формы меток для кодировщика
        labels_reshaped = labels.reshape(-1, 1)
        
        # Подгонка и преобразование
        encoder.fit(labels_reshaped)
        encoded = encoder.transform(labels_reshaped)
        
        return encoded

    def get_data_summary(self, metadata: Dict[str, Any]) -> str:
        """
        Получение сводки набора данных.

        Args:
            metadata: Метаданные предобработанных данных.

        Returns:
            str: Форматированная строка сводки.
        """
        summary = f"""
        Сводка набора данных
        ====================
        Всего примеров: {metadata['train_size'] + metadata['val_size'] + metadata['test_size']}
        Тренировочных примеров: {metadata['train_size']}
        Валидационных примеров: {metadata['val_size']}
        Тестовых примеров: {metadata['test_size']}
        Количество классов: {metadata['num_classes']}
        Входных признаков: {metadata['input_shape']}
        Распределение классов: Сбалансировано (с использованием весов классов)
        """
        return summary
