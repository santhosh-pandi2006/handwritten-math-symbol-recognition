import tensorflow as tf
import numpy as np

from preprocess import preprocess_image

# ==========================================
# SETTINGS
# ==========================================

MODEL_PATH = r"model\best_model.keras"

IMAGE_SIZE = (64, 64)

# Must match the training class order
display_names = [
    ".",
    "÷",
    "8",
    "=",
    "5",
    "4",
    "-",
    "9",
    "1",
    "+",
    "7",
    "6",
    "3",
    "×",
    "2",
    "0"
]


# ==========================================
# LOAD MODEL
# ==========================================

print("Loading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ==========================================
# IMAGE PREPROCESSING
# ==========================================


# ==========================================
# PREDICT SYMBOL
# ==========================================

def predict_symbol(image_path):

    image = preprocess_image(
        image_path
    )

    # Get probabilities
    predictions = model.predict(
        image,
        verbose=0
    )[0]

    # Highest probability
    predicted_index = np.argmax(
        predictions
    )

    confidence = (
        predictions[predicted_index]
        * 100
    )

    predicted_symbol = display_names[
        predicted_index
    ]

    return predicted_symbol, confidence


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    image_path = input(
    "\nEnter the path of the handwritten image: "
).strip().strip('"')

    try:

        symbol, confidence = predict_symbol(
            image_path
        )

        print("\n===================================")
        print("PREDICTION RESULT")
        print("===================================")

        print(
            "Predicted Symbol:",
            symbol
        )

        print(
            f"Confidence: {confidence:.2f}%"
        )

        print("===================================")

    except Exception as e:

        print("\nError:", e)