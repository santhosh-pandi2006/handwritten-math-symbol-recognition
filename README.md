# Handwritten Mathematical Symbol Recognition

A CNN-based deep learning system for recognizing handwritten mathematical symbols from both digital images and photographed handwritten images.

## Features

- Recognizes 16 mathematical symbols and digits
- Supports digital and photographed handwritten images
- Universal image preprocessing using OpenCV
- CNN-based classification using TensorFlow/Keras
- Displays prediction confidence and top-3 predictions
- Interactive Streamlit web application

## Technologies

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit

## Model

- Input Size: 64 × 64
- Architecture: Convolutional Neural Network (CNN)
- Number of Classes: 16
- Evaluation Accuracy: 98.12%

## Supported Symbols

`0 1 2 3 4 5 6 7 8 9`

`+ − × ÷ = .`

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt