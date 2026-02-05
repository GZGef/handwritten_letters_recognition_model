"""
Утилиты визуализации для обучения и оценки модели.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
from typing import Dict, Any, List, Optional
import streamlit as st

from src.config import WORD_DICT


class Visualizer:
    """Обрабатывает визуализацию результатов обучения и оценки модели."""

    def __init__(self):
        """Инициализация визуализатора."""
        sns.set_style("whitegrid")

    def plot_training_history(self, history: Any, figsize: tuple = (12, 5)) -> None:
        """
        Построение графиков истории обучения (точность и потери).

        Args:
            history: Объект истории Keras.
            figsize: Размер фигуры (ширина, высота).
        """
        fig, axes = plt.subplots(1, 2, figsize=figsize)

        # График точности
        axes[0].plot(history.history['accuracy'], label='Тренировка', linewidth=2)
        axes[0].plot(history.history['val_accuracy'], label='Валидация', linewidth=2)
        axes[0].set_title('Точность обучения', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Эпохи', fontsize=12)
        axes[0].set_ylabel('Точность', fontsize=12)
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)

        # График потерь
        axes[1].plot(history.history['loss'], label='Тренировка', linewidth=2)
        axes[1].plot(history.history['val_loss'], label='Валидация', linewidth=2)
        axes[1].set_title('Потери обучения', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Эпохи', fontsize=12)
        axes[1].set_ylabel('Потери', fontsize=12)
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
        Построение матрицы ошибок и вычисление средней точности.

        Args:
            y_true: Истинные метки.
            y_pred: Предсказанные метки.
            class_labels: Список меток классов.
            figsize: Размер фигуры.

        Returns:
            Средняя точность распознавания.
        """
        if class_labels is None:
            class_labels = [WORD_DICT[i] for i in range(len(WORD_DICT))]

        # Вычисление матрицы ошибок
        cm = confusion_matrix(y_true, y_pred, normalize='true')
        cm = np.around(cm, 2)

        # Создание фигуры
        fig, ax = plt.subplots(figsize=figsize)
        ax.set_title('Матрица ошибок', fontsize=18, fontweight='bold', pad=20)

        # Построение матрицы ошибок
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_labels)
        disp.plot(ax=ax, cmap='Blues', values_format='.2f')

        # Настройка меток
        ax.set_xticks(np.arange(len(class_labels)))
        ax.set_xticklabels(class_labels, rotation=45, ha='right')
        ax.set_yticks(np.arange(len(class_labels)))
        ax.set_yticklabels(class_labels)

        # Удаление цветовой шкалы
        if ax.images:
            plt.gca().images[-1].colorbar.remove()

        # Добавление меток
        ax.set_xlabel('Предсказанные классы', fontsize=14, fontweight='bold')
        ax.set_ylabel('Истинные классы', fontsize=14, fontweight='bold')

        plt.tight_layout()
        st.pyplot(fig)

        # Вычисление средней точности
        avg_accuracy = cm.diagonal().mean()
        st.write(f"**Средняя точность распознавания: {avg_accuracy * 100:.1f}%**")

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
        Построение примеров предсказаний с истинными и предсказанными метками.

        Args:
            x_test: Тестовые изображения.
            y_true: Истинные метки.
            y_pred: Предсказанные метки.
            word_dict: Словарь соответствия индексов классов и букв.
            num_samples: Количество примеров для отображения.
        """
        # Выбор случайных примеров
        indices = np.random.choice(len(x_test), min(num_samples, len(x_test)), replace=False)

        # Вычисление размеров сетки
        cols = 5
        rows = (len(indices) + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
        axes = axes.flatten() if isinstance(axes, np.ndarray) else [axes]

        for idx, sample_idx in enumerate(indices):
            if idx >= len(axes):
                break

            # Изменение формы изображения
            img = x_test[sample_idx].reshape(28, 28)

            # Получение меток
            true_label = word_dict[int(y_true[sample_idx])]
            pred_label = word_dict[int(y_pred[sample_idx])]

            # Определение цвета на основе правильности
            is_correct = true_label == pred_label
            color = 'green' if is_correct else 'red'

            # Построение изображения
            axes[idx].imshow(img, cmap='gray')
            axes[idx].set_title(
                f'Истинно: {true_label}\nПредсказано: {pred_label}',
                color=color,
                fontsize=10,
                fontweight='bold'
            )
            axes[idx].axis('off')

        # Скрытие неиспользуемых подграфиков
        for idx in range(len(indices), len(axes)):
            axes[idx].axis('off')

        plt.suptitle('Примеры предсказаний (Зеленый = Правильно, Красный = Неправильно)', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)

    def plot_class_distribution(self, y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray) -> None:
        """
        Построение распределения классов по наборам train, validation и test.

        Args:
            y_train: Тренировочные метки.
            y_val: Валидационные метки.
            y_test: Тестовые метки.
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        datasets = [
            ('Тренировочный', y_train),
            ('Валидационный', y_val),
            ('Тестовый', y_test)
        ]

        for idx, (title, labels) in enumerate(datasets):
            unique, counts = np.unique(labels, return_counts=True)
            letters = [WORD_DICT[int(u)] for u in unique]

            axes[idx].bar(letters, counts, color='skyblue', edgecolor='black', alpha=0.7)
            axes[idx].set_title(f'{title} набор\nВсего: {len(labels)}', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Буквы', fontsize=10)
            axes[idx].set_ylabel('Количество', fontsize=10)
            axes[idx].tick_params(axis='x', rotation=45)
            axes[idx].grid(True, alpha=0.3, axis='y')

        plt.suptitle('Распределение классов по наборам данных', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)

    def plot_accuracy_comparison(self, accuracies: Dict[str, float]) -> None:
        """
        Построение сравнения точности разных конфигураций модели или запусков обучения.

        Args:
            accuracies: Словарь, сопоставляющий названия конфигураций со значениями точности.
        """
        fig, ax = plt.subplots(figsize=(10, 6))

        configs = list(accuracies.keys())
        acc_values = list(accuracies.values())

        bars = ax.bar(configs, acc_values, color='lightcoral', edgecolor='black', alpha=0.7)

        # Добавление значений на столбцы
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

        ax.set_title('Сравнение точности моделей', fontsize=14, fontweight='bold')
        ax.set_xlabel('Конфигурация', fontsize=12)
        ax.set_ylabel('Точность', fontsize=12)
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        st.pyplot(fig)

    def print_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray) -> None:
        """
        Вывод отчета классификации.

        Args:
            y_true: Истинные метки.
            y_pred: Предсказанные метки.
        """
        report = classification_report(y_true, y_pred, target_names=[WORD_DICT[i] for i in range(26)])
        st.text("Отчет классификации:")
        st.text(report)
