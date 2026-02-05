"""
Модуль предсказаний для распознавания рукописных букв.
"""

import numpy as np
from PIL import Image
import io
from typing import Tuple, Optional

from src.config import IMAGE_SIZE, WORD_DICT, SUPPORTED_IMAGE_FORMATS
from src.model import LetterRecognitionModel


class Predictor:
    """Обрабатывает предсказания рукописных букв из изображений."""

    def __init__(self, model: LetterRecognitionModel):
        """
        Инициализация предиктора.

        Args:
            model: Обученная модель LetterRecognitionModel.
        """
        self.model = model
        self.word_dict = WORD_DICT

    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        """
        Предобработка изображения для предсказания.

        Args:
            image: Объект PIL Image.

        Returns:
            np.ndarray: Предобработанное изображение в формате numpy array.
        """
        # Преобразование в градации серого
        if image.mode != 'L':
            image = image.convert('L')

        # Изменение размера до 28x28
        image = image.resize(IMAGE_SIZE)

        # Преобразование в numpy array и нормализация
        image_array = np.array(image).astype('float32') / 255.0

        # Выравнивание и добавление размерности батча
        image_array = image_array.flatten()
        image_array = np.expand_dims(image_array, axis=0)

        return image_array

    def predict_from_image(self, image: Image.Image) -> Tuple[str, float, np.ndarray]:
        """
        Предсказание буквы из PIL Image.

        Args:
            image: Объект PIL Image.

        Returns:
            Кортеж из (предсказанная буква, уверенность, вероятности).
        """
        # Предобработка изображения
        processed_image = self.preprocess_image(image)

        # Получение предсказаний
        probabilities = self.model.predict(processed_image)
        predicted_class = np.argmax(probabilities, axis=1)[0]
        confidence = probabilities[0][predicted_class]

        # Получение буквы
        predicted_letter = self.word_dict[predicted_class]

        return predicted_letter, float(confidence), probabilities

    def predict_from_file(self, file_bytes: bytes, filename: str) -> Tuple[str, float, np.ndarray]:
        """
        Предсказание буквы из байтов файла.

        Args:
            file_bytes: Содержимое файла в виде байтов.
            filename: Имя файла.

        Returns:
            Кортеж из (предсказанная буква, уверенность, вероятности).
        """
        # Валидация формата файла
        file_ext = filename.split('.')[-1].lower()
        if file_ext not in SUPPORTED_IMAGE_FORMATS:
            raise ValueError(f"Неподдерживаемый формат файла: {file_ext}. Поддерживаемые форматы: {SUPPORTED_IMAGE_FORMATS}")

        # Загрузка изображения из байтов
        image = Image.open(io.BytesIO(file_bytes))

        # Предсказание
        return self.predict_from_image(image)

    def predict_from_array(self, image_array: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """
        Предсказание буквы из numpy array.

        Args:
            image_array: Изображение в формате numpy array (28x28 или 784 выровненное).

        Returns:
            Кортеж из (предсказанная буква, уверенность, вероятности).
        """
        # Проверка правильности формы
        if image_array.ndim == 2:
            # 2D изображение (28x28)
            image_array = image_array.flatten()
        elif image_array.ndim == 1:
            # Уже выровнено
            pass
        else:
            raise ValueError(f"Неверная форма массива изображения: {image_array.shape}. Ожидается (28, 28) или (784,)")

        # Добавление размерности батча
        image_array = np.expand_dims(image_array, axis=0)

        # Получение предсказаний
        probabilities = self.model.predict(image_array)
        predicted_class = np.argmax(probabilities, axis=1)[0]
        confidence = probabilities[0][predicted_class]

        # Получение буквы
        predicted_letter = self.word_dict[predicted_class]

        return predicted_letter, float(confidence), probabilities

    def get_prediction_details(self, probabilities: np.ndarray, top_k: int = 3) -> str:
        """
        Получение детальной информации о предсказании.

        Args:
            probabilities: Вероятности выхода модели.
            top_k: Количество топ предсказаний для отображения.

        Returns:
            Форматированная строка с деталями предсказания.
        """
        # Получение топ k предсказаний
        flat_probs = probabilities.flatten()
        top_indices = np.argsort(flat_probs)[-top_k:][::-1]
        top_probs = flat_probs[top_indices]

        details = f"Топ {top_k} предсказаний:\n"
        for idx, (letter, prob) in enumerate(zip(
            [self.word_dict[i] for i in top_indices],
            top_probs
        )):
            details += f"  {idx + 1}. {letter}: {prob:.2%}\n"

        return details

    def validate_prediction(self, predicted_letter: str, true_letter: str) -> bool:
        """
        Валидация соответствия предсказания истинной метке.

        Args:
            predicted_letter: Предсказанная буква.
            true_letter: Истинная буква.

        Returns:
            True если предсказание правильно, False иначе.
        """
        return predicted_letter.upper() == true_letter.upper()
