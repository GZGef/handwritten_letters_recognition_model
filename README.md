# Handwritten Letters Recognition Model 📝

A professional machine learning project for recognizing handwritten letters (A-Z) using neural networks with an interactive Streamlit web interface.

## 📋 Project Overview

This project implements a neural network model to recognize handwritten letters from the A-Z dataset. It provides a complete machine learning pipeline including data loading, model training, evaluation, and prediction capabilities through an intuitive web interface.

### 🎯 Features

- **Interactive Web Interface**: Built with Streamlit for easy experimentation
- **Configurable Neural Network**: Customize architecture (layers, neurons, activation functions)
- **Real-time Training**: Watch model training progress with live metrics
- **Comprehensive Evaluation**: Confusion matrix, classification reports, and visualizations
- **Custom Image Prediction**: Upload your own handwritten letters for prediction
- **Dataset Exploration**: Visualize data distribution and sample images
- **Professional Code Structure**: Modular, well-documented, and maintainable

## 📊 Dataset

The project uses the **A-Z Handwritten Letters Dataset** containing over 370,000 samples of handwritten letters (A-Z) in grayscale format.

- **Format**: CSV file with 785 columns (1 label + 784 pixel values)
- **Image Size**: 28×28 pixels
- **Classes**: 26 letters (A-Z)
- **Source**: Google Drive (automatically downloaded on first run)

## 🏗️ Project Structure

```
handwritten_letters_recognition_model/
├── app.py                          # Main Streamlit application
├── src/                            # Source code
│   ├── __init__.py                # Package initialization
│   ├── config.py                  # Configuration constants
│   ├── data_loader.py             # Data loading and preprocessing
│   ├── model.py                   # Neural network model
│   ├── visualization.py           # Visualization utilities
│   └── predictor.py               # Prediction module
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── LICENSE                        # Apache 2.0 License
├── CODE_OF_CONDUCT.md             # Community guidelines
├── CONTRIBUTING.md                # Contribution guidelines
├── RELEASE_NOTES.md               # Version history
└── .gitignore                     # Git ignore file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/GZGef/handwritten_letters_recognition_model.git
   cd handwritten_letters_recognition_model
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   streamlit run app.py
   ```

4. **Open in browser**:
   The application will open automatically in your default browser (usually at `http://localhost:8501`)

## 📖 Usage Guide

### Step 1: Load Data
- Navigate to the "Load Data" page
- Click "Download and Load Dataset"
- Wait for the dataset to download and preprocess (first run may take a few minutes)

### Step 2: Build Model
- Go to the "Build Model" page
- Configure your neural network architecture:
  - Number of hidden layers (1-5)
  - Neurons per layer (16-512)
- View the model summary

### Step 3: Train Model
- Navigate to "Train Model"
- Set training parameters:
  - Number of epochs (1-50)
  - Batch size (32, 64, 128, 256, 512)
- Click "Train Model" and watch the training progress

### Step 4: Evaluate
- Go to "Evaluate" page
- View comprehensive evaluation metrics:
  - Training history plots
  - Confusion matrix
  - Classification report
  - Sample predictions
  - Class distribution

### Step 5: Predict
- Navigate to "Predict"
- Upload an image of a handwritten letter (PNG, JPG, JPEG)
- Click "Predict" to see the result

## 🔧 Configuration

All configuration parameters are defined in `src/config.py`:

```python
# Training configuration
DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 128
LEARNING_RATE = 5e-4

# Model configuration
NUM_CLASSES = 26  # Letters A-Z
INPUT_SHAPE = (784,)  # 28x28 flattened images
IMAGE_SIZE = (28, 28)

# Data split
TEST_SIZE = 0.2
VALIDATION_SIZE = 0.25
```

## 📦 Dependencies

Key libraries used in this project:

- **Streamlit**: Web interface
- **TensorFlow/Keras**: Deep learning framework
- **NumPy**: Numerical operations
- **Pandas**: Data manipulation
- **Matplotlib/Seaborn**: Visualization
- **Scikit-learn**: Machine learning utilities
- **Pillow**: Image processing
- **Gdown**: Google Drive downloads

## 🎓 Model Architecture

The neural network architecture is fully configurable:

- **Input Layer**: 784 neurons (28×28 flattened image)
- **Hidden Layers**: 1-5 layers with 16-512 neurons each
- **Activation**: ReLU for hidden layers
- **Output Layer**: 26 neurons with softmax activation
- **Optimizer**: RMSprop (learning rate: 5e-4)
- **Loss**: Categorical Crossentropy
- **Metrics**: Accuracy

## 📈 Performance

Typical performance metrics (may vary based on architecture):

- **Test Accuracy**: 85-95%
- **Training Time**: 5-15 minutes (depending on hardware and configuration)
- **Inference Time**: < 10ms per image

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### How to Contribute

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📜 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: A-Z Handwritten Letters Dataset
- **Framework**: TensorFlow/Keras
- **Interface**: Streamlit
- **Author**: GZGef

## 📧 Contact

For questions or support, please open an issue on GitHub.

## 🔗 Related Projects

- [TensorFlow](https://www.tensorflow.org/) - Deep learning framework
- [Streamlit](https://streamlit.io/) - Fast data apps framework
- [Scikit-learn](https://scikit-learn.org/) - Machine learning library

## 📝 Version History

See [RELEASE_NOTES.md](RELEASE_NOTES.md) for version history and changelog.

---

**Happy Coding!** 🚀