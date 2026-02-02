"""
Prediction module for handwritten letters recognition.
"""

import numpy as np
from PIL import Image
import io
from typing import Tuple, Optional

from src.config import IMAGE_SIZE, WORD_DICT, SUPPORTED_IMAGE_FORMATS
from src.model import LetterRecognitionModel


class Predictor:
    """Handles prediction of handwritten letters from images."""

    def __init__(self, model: LetterRecognitionModel):
        """
        Initialize the predictor.

        Args:
            model: Trained LetterRecognitionModel instance.
        """
        self.model = model
        self.word_dict = WORD_DICT

    def preprocess_image(self, image: Image.Image) -> np.ndarray:
        """
        Preprocess an image for prediction.

        Args:
            image: PIL Image object.

        Returns:
            np.ndarray: Preprocessed image as numpy array.
        """
        # Convert to grayscale
        if image.mode != 'L':
            image = image.convert('L')

        # Resize to 28x28
        image = image.resize(IMAGE_SIZE)

        # Convert to numpy array and normalize
        image_array = np.array(image).astype('float32') / 255.0

        # Flatten and add batch dimension
        image_array = image_array.flatten()
        image_array = np.expand_dims(image_array, axis=0)

        return image_array

    def predict_from_image(self, image: Image.Image) -> Tuple[str, float, np.ndarray]:
        """
        Predict letter from PIL Image.

        Args:
            image: PIL Image object.

        Returns:
            Tuple of (predicted_letter, confidence, probabilities).
        """
        # Preprocess image
        processed_image = self.preprocess_image(image)

        # Get predictions
        probabilities = self.model.predict(processed_image)
        predicted_class = np.argmax(probabilities, axis=1)[0]
        confidence = probabilities[0][predicted_class]

        # Get letter
        predicted_letter = self.word_dict[predicted_class]

        return predicted_letter, float(confidence), probabilities

    def predict_from_file(self, file_bytes: bytes, filename: str) -> Tuple[str, float, np.ndarray]:
        """
        Predict letter from file bytes.

        Args:
            file_bytes: File content as bytes.
            filename: Name of the file.

        Returns:
            Tuple of (predicted_letter, confidence, probabilities).
        """
        # Validate file format
        file_ext = filename.split('.')[-1].lower()
        if file_ext not in SUPPORTED_IMAGE_FORMATS:
            raise ValueError(f"Unsupported file format: {file_ext}. Supported formats: {SUPPORTED_IMAGE_FORMATS}")

        # Load image from bytes
        image = Image.open(io.BytesIO(file_bytes))

        # Predict
        return self.predict_from_image(image)

    def predict_from_array(self, image_array: np.ndarray) -> Tuple[str, float, np.ndarray]:
        """
        Predict letter from numpy array.

        Args:
            image_array: Image as numpy array (28x28 or 784 flattened).

        Returns:
            Tuple of (predicted_letter, confidence, probabilities).
        """
        # Ensure correct shape
        if image_array.ndim == 2:
            # 2D image (28x28)
            image_array = image_array.flatten()
        elif image_array.ndim == 1:
            # Already flattened
            pass
        else:
            raise ValueError(f"Invalid image array shape: {image_array.shape}. Expected (28, 28) or (784,)")

        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)

        # Get predictions
        probabilities = self.model.predict(image_array)
        predicted_class = np.argmax(probabilities, axis=1)[0]
        confidence = probabilities[0][predicted_class]

        # Get letter
        predicted_letter = self.word_dict[predicted_class]

        return predicted_letter, float(confidence), probabilities

    def get_prediction_details(self, probabilities: np.ndarray, top_k: int = 3) -> str:
        """
        Get detailed prediction information.

        Args:
            probabilities: Model output probabilities.
            top_k: Number of top predictions to show.

        Returns:
            Formatted string with prediction details.
        """
        # Get top k predictions
        flat_probs = probabilities.flatten()
        top_indices = np.argsort(flat_probs)[-top_k:][::-1]
        top_probs = flat_probs[top_indices]

        details = f"Top {top_k} predictions:\n"
        for idx, (letter, prob) in enumerate(zip(
            [self.word_dict[i] for i in top_indices],
            top_probs
        )):
            details += f"  {idx + 1}. {letter}: {prob:.2%}\n"

        return details

    def validate_prediction(self, predicted_letter: str, true_letter: str) -> bool:
        """
        Validate if prediction matches true label.

        Args:
            predicted_letter: Predicted letter.
            true_letter: True letter.

        Returns:
            True if prediction is correct, False otherwise.
        """
        return predicted_letter.upper() == true_letter.upper()