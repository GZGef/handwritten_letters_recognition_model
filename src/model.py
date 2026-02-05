"""
Нейронная сеть для распознавания рукописных букв.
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
    """Нейронная сеть для распознавания рукописных букв."""

    def __init__(self, input_shape: int, num_classes: int = NUM_CLASSES):
        """
        Инициализация модели.

        Args:
            input_shape: Количество входных признаков (784 для 28x28 изображений).
            num_classes: Количество выходных классов (26 для A-Z).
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
        Построение нейронной сети с настраиваемой архитектурой.

        Args:
            hidden_layers: Количество скрытых слоев.
            neurons_per_layer: Количество нейронов в каждом скрытом слое.
            activation: Функция активации для скрытых слоев.
            output_activation: Функция активации для выходного слоя.

        Returns:
            Скомпилированная модель Keras.
        """
        # Входной слой
        input_layer = Input(shape=(self.input_shape,))
        x = input_layer

        # Скрытые слои
        for i in range(hidden_layers):
            x = Dense(neurons_per_layer, activation=activation, name=f'hidden_layer_{i+1}')(x)

        # Выходной слой
        output_layer = Dense(self.num_classes, activation=output_activation, name='output_layer')(x)

        # Создание модели
        self.model = Model(input_layer, output_layer)

        # Компиляция модели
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
        Построение пользовательской нейронной сети с заданными конфигурациями слоев.

        Args:
            layer_configs: Список словарей с ключами 'neurons' и 'activation'.
            optimizer: Имя оптимизатора ('rmsprop' или 'adam').
            learning_rate: Скорость обучения для оптимизатора.

        Returns:
            Скомпилированная модель Keras.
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

        # Выбор оптимизатора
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
        Обучение модели.

        Args:
            x_train: Тренировочные признаки.
            y_train: Тренировочные метки (one-hot закодированные).
            x_val: Валидационные признаки.
            y_val: Валидационные метки (one-hot закодированные).
            epochs: Количество эпох обучения.
            batch_size: Размер батча для обучения.
            class_weights: Словарь весов классов для несбалансированных данных.
            callbacks: Список колбэков Keras.
            verbose: Уровень детализации.

        Returns:
            Объект истории обучения.
        """
        if self.model is None:
            raise ValueError("Модель не построена. Сначала вызовите build_model().")

        # Колбэки по умолчанию, если не предоставлены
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
        Оценка модели на тестовых данных.

        Args:
            x_test: Тестовые признаки.
            y_test: Тестовые метки (one-hot закодированные).

        Returns:
            Кортеж из (loss, accuracy).
        """
        if self.model is None:
            raise ValueError("Модель не построена. Сначала вызовите build_model().")

        loss, accuracy = self.model.evaluate(x_test, y_test, verbose=0)
        return loss, accuracy

    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Получение предсказаний на входных данных.

        Args:
            x: Входные признаки.

        Returns:
            Вероятности классов.
        """
        if self.model is None:
            raise ValueError("Модель не построена. Сначала вызовите build_model().")

        return self.model.predict(x, verbose=0)

    def predict_class(self, x: np.ndarray) -> int:
        """
        Предсказание метки класса для одного примера.

        Args:
            x: Один входной пример.

        Returns:
            Индекс предсказанного класса.
        """
        predictions = self.predict(x)
        return np.argmax(predictions, axis=1)[0]

    def get_model_summary(self) -> str:
        """
        Получение сводки архитектуры модели.

        Returns:
            Строка со сводкой модели.
        """
        if self.model is None:
            return "Модель не построена."

        string_list = []
        self.model.summary(print_fn=lambda x: string_list.append(x))
        return '\n'.join(string_list)

    def save_model(self, filepath: str) -> None:
        """
        Сохранение обученной модели.

        Args:
            filepath: Путь для сохранения модели.
        """
        if self.model is None:
            raise ValueError("Модель не построена. Сначала вызовите build_model().")

        self.model.save(filepath)
        print(f"Модель сохранена в {filepath}")

    def load_model(self, filepath: str) -> None:
        """
        Загрузка обученной модели.

        Args:
            filepath: Путь к сохраненной модели.
        """
        from keras.models import load_model as keras_load_model
        self.model = keras_load_model(filepath)
        print(f"Модель загружена из {filepath}")
