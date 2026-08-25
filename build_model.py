import tensorflow as tf
from tensorflow.keras import layers, models

# ==========================================
# SETTINGS
# ==========================================

IMAGE_SIZE = 64
NUM_CLASSES = 16


# ==========================================
# BUILD CNN MODEL
# ==========================================

model = models.Sequential([

    # Input
    layers.Input(
        shape=(IMAGE_SIZE, IMAGE_SIZE, 1)
    ),

    # First convolution block
    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),


    # Second convolution block
    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),


    # Third convolution block
    layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),


    # Convert feature maps into vector
    layers.Flatten(),


    # Fully connected layer
    layers.Dense(
        128,
        activation="relu"
    ),


    # Prevent overfitting
    layers.Dropout(
        0.5
    ),


    # Output layer
    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(

    optimizer="adam",

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)


# ==========================================
# DISPLAY MODEL
# ==========================================

model.summary()