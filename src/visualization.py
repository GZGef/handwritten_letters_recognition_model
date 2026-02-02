"""
Visualization utilities for model training and evaluation.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from typing import Dict, Any, List, Optional
import streamlit as st

from src.config import WORD_DICT


class Visualizer:
    """Handles visualization of model training and evaluation results."""

    def __init__(self):
        """Initialize the visualizer."""
        sns.set_style("whitegrid")

    def plot_training_history(self, history: Any, figsize: tuple = (12, 5)) -> None:
        """
        Plot training history (accuracy and loss).

        Args:
            history: Keras history object.
            figsize: Figure size (width, height).
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # Accuracy plot
        axes[0].plot(history.history['accuracy'], label='Training', linewidth=2)
        axes[0].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
        axes[0].set_title('Training Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epochs', fontsize=12)
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)

        # Loss plot
        axes[1].plot(history.history['loss'], label='Training', linewidth=2)
        axes[1].plot(history.history['val_loss'], label='Validation', linewidth=2)
        axes[1].set_title('Training Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epochs', fontsize=12)
        axes[1].set_ylabel('Loss', fontsize=12)
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig)

    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        class_labels: Optional[List[str]] = None,
        figsize: tuple = (15, 15)
    ) -> float:
        """
        Plot confusion matrix and calculate average accuracy.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            class_labels: List of class labels.
            figsize: Figure size.

        Returns:
            Average recognition accuracy.
        """
        if class_labels is None:
            class_labels = [WORD_DICT[i] for i in range(len(WORD_DICT))]

        # Calculate confusion matrix
        cm = confusion_matrix(y_true, y_pred, normalize='true')
        cm = np.around(cm, 2)

        # Create figure
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_title('Confusion Matrix', fontsize=18, fontweight='bold', pad=20)

        # Plot confusion matrix
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
        disp.plot(ax=ax, cmap='Blues', values_format='.2f')

        # Customize labels
        ax.set_xticks(np.arange(len(class_labels)))
        ax.set_xticklabels(class_labels, rotation=45, ha='right')
        ax.set_yticks(np.arange(len(class_labels)))
        ax.set_yticklabels(class_labels)

        # Remove colorbar
        if ax.images:
            plt.gca().images[-1].colorbar.remove()

        # Add labels
        ax.set_xlabel('Predicted Classes', fontsize=14, fontweight='bold')
        ax.set_ylabel('True Classes', fontsize=14, fontweight='bold')

        plt.tight_layout()
        st.pyplot(fig)

        # Calculate average accuracy
        avg_accuracy = cm.diagonal().mean()
        st.write(f"**Average Recognition Accuracy: {avg_accuracy * 100:.1f}%**")

        return avg_accuracy

    def plot_prediction_samples(
        self,
        x_test: np.ndarray,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        word_dict: Dict[int, str],
        num_samples: int = 10
    ) -> None:
        """
        Plot sample predictions with true and predicted labels.

        Args:
            x_test: Test images.
            y_true: True labels.
            y_pred: Predicted labels.
            word_dict: Dictionary mapping class indices to letters.
            num_samples: Number of samples to display.
        """
        # Select random samples
        indices = np.random.choice(len(x_test), min(num_samples, len(x_test)), replace=False)

        # Calculate grid dimensions
        cols = 5
        rows = (len(indices) + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
        axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

        for idx, sample_idx in enumerate(indices):
            if idx >= len(axes):
                break

            # Reshape image
            img = x_test[sample_idx].reshape(28, 28)

            # Get labels
            true_label = word_dict[int(y_true[sample_idx])]
            pred_label = word_dict[int(y_pred[sample_idx])]

            # Determine color based on correctness
            is_correct = true_label == pred_label
            color = 'green' if is_correct else 'red'

            # Plot image
            axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(
                f'True: {true_label}\nPred: {pred_label}',
                color=color,
                fontsize=10,
                fontweight='bold'
            )
            axes[idx].axis('off')

        # Hide unused subplots
        for idx in range(len(indices), len(axes)):
            axes[idx].axis('off')

        plt.suptitle('Sample Predictions (Green = Correct, Red = Incorrect)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)

    def plot_class_distribution(self, y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray) -> None:
        """
        Plot class distribution across train, validation, and test sets.

        Args:
            y_train: Training labels.
            y_val: Validation labels.
            y_test: Test labels.
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        datasets = [
            ('Training', y_train),
            ('Validation', y_val),
            ('Test', y_test)
        ]

        for idx, (title, labels) in enumerate(datasets):
            unique, counts = np.unique(labels, return_counts=True)
            letters = [WORD_DICT[int(u)] for u in unique]

            axes[idx].bar(letters, counts, color='skyblue', edgecolor='black', alpha=0.7)
            axes[idx].set_title(f'{title} Set\nTotal: {len(labels)}', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Letters', fontsize=10)
            axes[idx].set_ylabel('Count', fontsize=10)
            axes[idx].tick_params(axis='x', rotation=45)
            axes[idx].grid(True, alpha=0.3, axis='y')

        plt.suptitle('Class Distribution Across Datasets', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)

    def plot_accuracy_comparison(self, accuracies: Dict[str, float]) -> None:
        """
        Plot comparison of different model configurations or training runs.

        Args:
            accuracies: Dictionary mapping configuration names to accuracy values.
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        configs = list(accuracies.keys())
        acc_values = list(accuracies.values())

        bars = ax.bar(configs, acc_values, color='lightcoral', edgecolor='black', alpha=0.7)

        # Add value labels on bars
        for bar, acc in zip(bars, acc_values):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.01,
                f'{acc:.2%}',
                ha='center',
                va='bottom',
                fontweight='bold'
            )

        ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
        ax.set_xlabel('Configuration', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        st.pyplot(fig)

    def print_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """
        Print classification report.

        Args:
            y_true: True labels.
            y_pred: Predicted labels.
        """
        report = classification_report(y_true, y_pred, target_names=[WORD_DICT[i] for i in range(26)])
        st.text("Classification Report:")
        st.text(report)