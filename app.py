"""
Streamlit application for handwritten letters recognition.

This application provides an interactive interface for:
1. Loading and exploring the A-Z handwritten letters dataset
2. Training a neural network model
3. Evaluating model performance
4. Making predictions on custom images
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
    """Initialize session state variables."""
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
    """Load and preprocess the dataset."""
    with st.spinner("Loading dataset..."):
        try:
            data_loader = DataLoader()
            dataset = data_loader.download_dataset()
            metadata = data_loader.preprocess_data(dataset)
            
            # Store in session state
            st.session_state.data_metadata = metadata
            st.session_state.word_dict = metadata['word_dict']
            
            st.success("Dataset loaded successfully!")
            st.info(data_loader.get_data_summary(metadata))
            
            return metadata
        except Exception as e:
            st.error(f"Failed to load dataset: {e}")
            return None


def build_model_interface(input_shape: int):
    """Build and display model configuration interface."""
    st.sidebar.header("Model Architecture")
    
    # Number of hidden layers
    layer_number = st.sidebar.radio(
        "Number of hidden layers",
        [1, 2, 3, 4, 5],
        index=1
    )
    
    # Layer configurations
    layer_configs = []
    for i in range(layer_number):
        neurons = st.sidebar.slider(
            f"Neurons in layer {i + 1}",
            min_value=16, max_value=512, value=64, step=4
        )
        layer_configs.append({'neurons': neurons, 'activation': 'relu'})
    
    # Build model
    model = LetterRecognitionModel(input_shape=input_shape)
    model.build_custom_model(layer_configs=layer_configs)
    
    st.session_state.model = model
    
    # Display model summary
    with st.expander("Model Architecture"):
        st.text(model.get_model_summary())
    
    return model


def train_model_interface():
    """Train the model with user configuration."""
    if st.session_state.model is None or st.session_state.data_metadata is None:
        st.error("Please load data and build a model first.")
        return
    
    st.sidebar.header("Training Configuration")
    
    # Training parameters
    epochs = st.sidebar.slider(
        "Number of epochs",
        min_value=1, max_value=50, value=DEFAULT_EPOCHS
    )
    
    batch_size = st.sidebar.selectbox(
        "Batch size",
        options=[32, 64, 128, 256, 512],
        index=2
    )
    
    # Train button
    if st.button("🚀 Train Model", type="primary"):
        with st.spinner("Training model..."):
            try:
                metadata = st.session_state.data_metadata
                model = st.session_state.model
                
                # Train the model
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
                
                # Store results
                st.session_state.history = history
                st.session_state.trained = True
                
                st.success("✅ Model training completed!")
                
                # Evaluate on test set
                test_loss, test_acc = model.evaluate(
                    metadata['x_test'],
                    metadata['y_test']
                )
                
                st.write(f"**Test Accuracy:** {test_acc:.4f}")
                st.write(f"**Test Loss:** {test_loss:.4f}")
                
            except Exception as e:
                st.error(f"Training failed: {e}")


def evaluate_model_interface():
    """Evaluate the trained model."""
    if not st.session_state.trained:
        st.info("Train the model first to evaluate it.")
        return
    
    metadata = st.session_state.data_metadata
    model = st.session_state.model
    
    st.header("📊 Model Evaluation")
    
    # Make predictions
    with st.spinner("Evaluating model..."):
        predictions = model.predict(metadata['x_test'])
        y_pred = np.argmax(predictions, axis=1)
        y_test_labels = np.argmax(metadata['y_test'], axis=1)
    
    # Visualization
    visualizer = Visualizer()
    
    # Training history
    if st.session_state.history:
        st.subheader("Training History")
        visualizer.plot_training_history(st.session_state.history)
    
    # Confusion matrix
    st.subheader("Confusion Matrix")
    avg_accuracy = visualizer.plot_confusion_matrix(
        y_test_labels,
        y_pred,
        [WORD_DICT[i] for i in range(26)]
    )
    
    # Classification report
    with st.expander("Classification Report"):
        visualizer.print_classification_report(y_test_labels, y_pred)
    
    # Sample predictions
    st.subheader("Sample Predictions")
    visualizer.plot_prediction_samples(
        metadata['x_test'],
        y_test_labels,
        y_pred,
        WORD_DICT,
        num_samples=10
    )
    
    # Class distribution
    st.subheader("Class Distribution")
    visualizer.plot_class_distribution(
        metadata['y_train_raw'],
        metadata['y_val_raw'],
        metadata['y_test_raw']
    )


def predict_interface():
    """Interface for making predictions on custom images."""
    if st.session_state.model is None:
        st.info("Please load and train a model first.")
        return
    
    st.header("🔮 Make Prediction")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload an image of a handwritten letter",
        type=["png", "jpg", "jpeg"],
        help="Upload a clear image of a handwritten letter (A-Z)"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(io.BytesIO(uploaded_file.read()))
        st.image(image, caption="Uploaded Image", width=150)
        
        # Make prediction
        if st.button("Predict", type="primary"):
            with st.spinner("Predicting..."):
                try:
                    predictor = Predictor(st.session_state.model)
                    predicted_letter, confidence, probabilities = predictor.predict_from_file(
                        uploaded_file.getvalue(),
                        uploaded_file.name
                    )
                    
                    # Display results
                    st.success(f"**Predicted Letter:** {predicted_letter}")
                    st.write(f"**Confidence:** {confidence:.2%}")
                    
                    # Show top predictions
                    details = predictor.get_prediction_details(probabilities, top_k=5)
                    st.text(details)
                    
                except Exception as e:
                    st.error(f"Prediction failed: {e}")


def main():
    """Main application function."""
    # Initialize session state
    initialize_session_state()
    
    # Title and description
    st.title("📝 Handwritten Letters Recognition")
    st.write(
        """
        This application helps you recognize handwritten letters (A-Z) using neural networks.
        You can:
        - Load and explore the dataset
        - Train a custom neural network model
        - Evaluate model performance
        - Make predictions on your own images
        """
    )
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Home", "Load Data", "Build Model", "Train Model", "Evaluate", "Predict"],
        index=0
    )
    
    # Page routing
    if page == "Home":
        st.header("Welcome!")
        st.write(
            """
            This is a machine learning project for recognizing handwritten letters (A-Z).
            
            **Dataset:** A-Z Handwritten Letters Dataset (370,000+ samples)
            
            **Model:** Neural network with configurable architecture
            
            **Features:**
            - Interactive model training
            - Real-time visualization
            - Custom image prediction
            - Detailed evaluation metrics
            
            **Getting Started:**
            1. Click 'Load Data' to download and preprocess the dataset
            2. Click 'Build Model' to configure your neural network
            3. Click 'Train Model' to train the network
            4. Click 'Evaluate' to see performance metrics
            5. Click 'Predict' to test on your own images
            """
        )
        
        # Display sample information
        st.info(
            """
            **Note:** This project uses TensorFlow/Keras for model training and Streamlit for the web interface.
            The first run may take some time to download the dataset (~100MB).
            """
        )
    
    elif page == "Load Data":
        st.header("Load Dataset")
        if st.button("Download and Load Dataset"):
            load_and_preprocess_data()
    
    elif page == "Build Model":
        st.header("Build Model")
        if st.session_state.data_metadata is None:
            st.info("Please load the dataset first.")
        else:
            input_shape = st.session_state.data_metadata['input_shape']
            build_model_interface(input_shape)
    
    elif page == "Train Model":
        st.header("Train Model")
        train_model_interface()
    
    elif page == "Evaluate":
        st.header("Evaluate Model")
        evaluate_model_interface()
    
    elif page == "Predict":
        st.header("Predict")
        predict_interface()


if __name__ == "__main__":
    main()