"""
Streamlit приложение для распознавания рукописных букв.

Это приложение предоставляет интерактивный интерфейс для:
1. Загрузки и исследования набора данных A-Z рукописных букв
2. Обучения нейронной сети
3. Оценки производительности модели
4. Предсказаний на пользовательских изображениях
"""

import warnings
warnings.simplefilter("ignore")

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io

# Import project modules
from src.config import WORD_DICT, DEFAULT_EPOCHS, DEFAULT_BATCH_SIZE
from src.data_loader import DataLoader
from src.model import LetterRecognitionModel
from src.visualization import Visualizer
from src.predictor import Predictor


# Configure page
st.set_page_config(
    page_title="Handwritten Letters Recognition",
    page_icon="📝",
    layout="wide"
)


def initialize_session_state():
    """Инициализация переменных сессии."""
    if 'word_dict' not in st.session_state:
        st.session_state.word_dict = WORD_DICT
    
    if 'history' not in st.session_state:
        st.session_state.history = []
    
    if 'trained' not in st.session_state:
        st.session_state.trained = False
    
    if 'model' not in st.session_state:
        st.session_state.model = None
    
    if 'data_metadata' not in st.session_state:
        st.session_state.data_metadata = None


def load_and_preprocess_data():
    """Загрузка и предобработка набора данных."""
    with st.spinner("Загрузка набора данных..."):
        try:
            data_loader = DataLoader()
            dataset = data_loader.download_dataset()
            metadata = data_loader.preprocess_data(dataset)
            
            # Сохранение в состояние сессии
            st.session_state.data_metadata = metadata
            st.session_state.word_dict = metadata['word_dict']
            
            st.success("Набор данных успешно загружен!")
            st.info(data_loader.get_data_summary(metadata))
            
            return metadata
        except Exception as e:
            st.error(f"Ошибка загрузки набора данных: {e}")
            return None


def build_model_interface(input_shape: int):
    """Построение и отображение интерфейса конфигурации модели."""
    st.sidebar.header("Архитектура модели")
    
    # Количество скрытых слоев
    layer_number = st.sidebar.radio(
        "Количество скрытых слоев",
        [1, 2, 3, 4, 5],
        index=1
    )
    
    # Конфигурация слоев
    layer_configs = []
    for i in range(layer_number):
        neurons = st.sidebar.slider(
            f"Нейронов в слое {i + 1}",
            min_value=16, max_value=512, value=64, step=4
        )
        layer_configs.append({'neurons': neurons, 'activation': 'relu'})
    
    # Построение модели
    model = LetterRecognitionModel(input_shape=input_shape)
    model.build_custom_model(layer_configs=layer_configs)
    
    st.session_state.model = model
    
    # Отображение сводки модели
    with st.expander("Архитектура модели"):
        st.text(model.get_model_summary())
    
    return model


def train_model_interface():
    """Обучение модели с пользовательской конфигурацией."""
    if st.session_state.model is None or st.session_state.data_metadata is None:
        st.error("Пожалуйста, сначала загрузите данные и постройте модель.")
        return
    
    st.sidebar.header("Конфигурация обучения")
    
    # Параметры обучения
    epochs = st.sidebar.slider(
        "Количество эпох",
        min_value=1, max_value=50, value=DEFAULT_EPOCHS
    )
    
    batch_size = st.sidebar.selectbox(
        "Размер батча",
        options=[32, 64, 128, 256, 512],
        index=2
    )
    
    # Кнопка обучения
    if st.button("🚀 Обучить модель", type="primary"):
        with st.spinner("Обучение модели..."):
            try:
                metadata = st.session_state.data_metadata
                model = st.session_state.model
                
                # Обучение модели
                history = model.train(
                    x_train=metadata['x_train'],
                    y_train=metadata['y_train'],
                    x_val=metadata['x_val'],
                    y_val=metadata['y_val'],
                    epochs=epochs,
                    batch_size=batch_size,
                    class_weights=metadata['class_weights'],
                    verbose=1
                )
                
                # Сохранение результатов
                st.session_state.history = history
                st.session_state.trained = True
                
                st.success("✅ Обучение модели завершено!")
                
                # Оценка на тестовом наборе
                test_loss, test_acc = model.evaluate(
                    metadata['x_test'],
                    metadata['y_test']
                )
                
                st.write(f"**Точность на тестовых данных:** {test_acc:.4f}")
                st.write(f"**Потери на тестовых данных:** {test_loss:.4f}")
                
            except Exception as e:
                st.error(f"Ошибка обучения: {e}")


def evaluate_model_interface():
    """Оценка обученной модели."""
    if not st.session_state.trained:
        st.info("Сначала обучите модель для оценки.")
        return
    
    metadata = st.session_state.data_metadata
    model = st.session_state.model
    
    st.header("📊 Оценка модели")
    
    # Получение предсказаний
    with st.spinner("Оценка модели..."):
        predictions = model.predict(metadata['x_test'])
        y_pred = np.argmax(predictions, axis=1)
        y_test_labels = np.argmax(metadata['y_test'], axis=1)
    
    # Визуализация
    visualizer = Visualizer()
    
    # История обучения
    if st.session_state.history:
        st.subheader("История обучения")
        visualizer.plot_training_history(st.session_state.history)
    
    # Матрица ошибок
    st.subheader("Матрица ошибок")
    avg_accuracy = visualizer.plot_confusion_matrix(
        y_test_labels,
        y_pred,
        [WORD_DICT[i] for i in range(26)]
    )
    
    # Отчет классификации
    with st.expander("Отчет классификации"):
        visualizer.print_classification_report(y_test_labels, y_pred)
    
    # Примеры предсказаний
    st.subheader("Примеры предсказаний")
    visualizer.plot_prediction_samples(
        metadata['x_test'],
        y_test_labels,
        y_pred,
        WORD_DICT,
        num_samples=10
    )
    
    # Распределение классов
    st.subheader("Распределение классов")
    visualizer.plot_class_distribution(
        metadata['y_train_raw'],
        metadata['y_val_raw'],
        metadata['y_test_raw']
    )


def predict_interface():
    """Интерфейс для предсказаний на пользовательских изображениях."""
    if st.session_state.model is None:
        st.info("Пожалуйста, сначала загрузите и обучите модель.")
        return
    
    st.header("🔮 Сделать предсказание")
    
    # Загрузчик файлов
    uploaded_file = st.file_uploader(
        "Загрузите изображение рукописной буквы",
        type=["png", "jpg", "jpeg"],
        help="Загрузите четкое изображение рукописной буквы (A-Z)"
    )
    
    if uploaded_file is not None:
        # Отображение загруженного изображения
        image = Image.open(io.BytesIO(uploaded_file.read()))
        st.image(image, caption="Загруженное изображение", width=150)
        
        # Сделать предсказание
        if st.button("Предсказать", type="primary"):
            with st.spinner("Предсказание..."):
                try:
                    predictor = Predictor(st.session_state.model)
                    predicted_letter, confidence, probabilities = predictor.predict_from_file(
                        uploaded_file.getvalue(),
                        uploaded_file.name
                    )
                    
                    # Отображение результатов
                    st.success(f"**Предсказанная буква:** {predicted_letter}")
                    st.write(f"**Уверенность:** {confidence:.2%}")
                    
                    # Показать топ предсказаний
                    details = predictor.get_prediction_details(probabilities, top_k=5)
                    st.text(details)
                    
                except Exception as e:
                    st.error(f"Ошибка предсказания: {e}")


def main():
    """Основная функция приложения."""
    # Инициализация состояния сессии
    initialize_session_state()
    
    # Заголовок и описание
    st.title("📝 Распознавание рукописных букв")
    st.write(
        """
        Это приложение помогает распознавать рукописные буквы (A-Z) с помощью нейронных сетей.
        Вы можете:
        - Загрузить и изучить набор данных
        - Обучить пользовательскую нейронную сеть
        - Оценить производительность модели
        - Сделать предсказания на своих изображениях
        """
    )
    
    # Навигация в сайдбаре
    st.sidebar.title("Навигация")
    page = st.sidebar.radio(
        "Перейти к",
        ["Главная", "Загрузить данные", "Построить модель", "Обучить модель", "Оценить", "Предсказать"],
        index=0
    )
    
    # Маршрутизация страниц
    if page == "Главная":
        st.header("Добро пожаловать!")
        st.write(
            """
            Это проект машинного обучения для распознавания рукописных букв (A-Z).
            
            **Набор данных:** A-Z Handwritten Letters Dataset (370,000+ примеров)
            
            **Модель:** Нейронная сеть с настраиваемой архитектурой
            
            **Возможности:**
            - Интерактивное обучение модели
            - Визуализация в реальном времени
            - Предсказание пользовательских изображений
            - Детальные метрики оценки
            
            **Начало работы:**
            1. Нажмите 'Загрузить данные' для загрузки и предобработки набора данных
            2. Нажмите 'Построить модель' для настройки архитектуры нейронной сети
            3. Нажмите 'Обучить модель' для обучения сети
            4. Нажмите 'Оценить' для просмотра метрик производительности
            5. Нажмите 'Предсказать' для тестирования на своих изображениях
            """
        )
        
        # Отображение примерной информации
        st.info(
            """
            **Примечание:** Этот проект использует TensorFlow/Keras для обучения модели и Streamlit для веб-интерфейса.
            Первый запуск может занять некоторое время для загрузки набора данных (~100MB).
            """
        )
    
    elif page == "Загрузить данные":
        st.header("Загрузить набор данных")
        if st.button("Загрузить и предобработать набор данных"):
            load_and_preprocess_data()
    
    elif page == "Построить модель":
        st.header("Построить модель")
        if st.session_state.data_metadata is None:
            st.info("Пожалуйста, сначала загрузите набор данных.")
        else:
            input_shape = st.session_state.data_metadata['input_shape']
            build_model_interface(input_shape)
    
    elif page == "Обучить модель":
        st.header("Обучить модель")
        train_model_interface()
    
    elif page == "Оценить":
        st.header("Оценить модель")
        evaluate_model_interface()
    
    elif page == "Предсказать":
        st.header("Предсказать")
        predict_interface()


if __name__ == "__main__":
    main()
