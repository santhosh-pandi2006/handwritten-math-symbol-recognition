import tensorflow as tf
import matplotlib.pyplot as plt
import os

# ==========================================
# SETTINGS
# ==========================================

TRAIN_DIR = r"dataset\archive (5)\train"
EVAL_DIR = r"dataset\archive (5)\eval"

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32
NUM_CLASSES = 16
EPOCHS = 15

MODEL_DIR = "model"

os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================
# CLASS NAMES
# ==========================================

train_classes = [
    "decimal",
    "div",
    "eight",
    "equal",
    "five",
    "four",
    "minus",
    "nine",
    "one",
    "plus cleaned",
    "seven",
    "six",
    "three",
    "times",
    "two",
    "zero"
]

eval_classes = [
    "decimal val",
    "div val",
    "eight",
    "equal val",
    "five",
    "four",
    "minus val",
    "nine",
    "one",
    "plus val",
    "seven",
    "six",
    "three",
    "times val",
    "two",
    "zero"
]


# ==========================================
# DISPLAY NAMES
# ==========================================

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
# LOAD TRAINING DATA
# ==========================================

print("Loading training dataset...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="categorical",
    class_names=train_classes,
    color_mode="grayscale",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)


# ==========================================
# LOAD EVALUATION DATA
# ==========================================

print("Loading evaluation dataset...")

eval_dataset = tf.keras.utils.image_dataset_from_directory(
    EVAL_DIR,
    labels="inferred",
    label_mode="categorical",
    class_names=eval_classes,
    color_mode="grayscale",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# NORMALIZE IMAGES
# ==========================================

def normalize(images, labels):

    images = tf.cast(images, tf.float32) / 255.0

    return images, labels


train_dataset = train_dataset.map(
    normalize,
    num_parallel_calls=tf.data.AUTOTUNE
)

eval_dataset = eval_dataset.map(
    normalize,
    num_parallel_calls=tf.data.AUTOTUNE
)


# ==========================================
# PREFETCH
# ==========================================

train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)

eval_dataset = eval_dataset.prefetch(
    tf.data.AUTOTUNE
)


# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
    tf.keras.layers.RandomTranslation(
        height_factor=0.08,
        width_factor=0.08
    )
])


# ==========================================
# BUILD CNN
# ==========================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(64, 64, 1)
    ),

    # Data augmentation
    data_augmentation,

    # CNN Block 1
    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(
        (2, 2)
    ),


    # CNN Block 2
    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(
        (2, 2)
    ),


    # CNN Block 3
    tf.keras.layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D(
        (2, 2)
    ),


    # Classification
    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )
])


# ==========================================
# COMPILE
# ==========================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# ==========================================
# MODEL SUMMARY
# ==========================================

print("\n==========================================")
print("CNN MODEL")
print("==========================================")

model.summary()


# ==========================================
# CALLBACKS
# ==========================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=os.path.join(
        MODEL_DIR,
        "best_model.keras"
    ),
    monitor="val_accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)


early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_accuracy",
    patience=4,
    restore_best_weights=True,
    verbose=1
)


# ==========================================
# TRAIN MODEL
# ==========================================

print("\n==========================================")
print("STARTING TRAINING")
print("==========================================")

history = model.fit(
    train_dataset,
    validation_data=eval_dataset,
    epochs=EPOCHS,
    callbacks=[
        checkpoint,
        early_stopping
    ]
)


# ==========================================
# SAVE FINAL MODEL
# ==========================================

model.save(
    os.path.join(
        MODEL_DIR,
        "math_symbol_cnn.keras"
    )
)

print("\nFinal model saved successfully.")


# ==========================================
# PLOT ACCURACY
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Training and Validation Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend()

plt.grid()

plt.tight_layout()

plt.savefig(
    os.path.join(
        MODEL_DIR,
        "accuracy.png"
    )
)

plt.show()


# ==========================================
# PLOT LOSS
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Training and Validation Loss")

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.legend()

plt.grid()

plt.tight_layout()

plt.savefig(
    os.path.join(
        MODEL_DIR,
        "loss.png"
    )
)

plt.show()


# ==========================================
# FINAL EVALUATION
# ==========================================

print("\n==========================================")
print("FINAL EVALUATION")
print("==========================================")

loss, accuracy = model.evaluate(
    eval_dataset,
    verbose=1
)

print("\nEvaluation Loss:", loss)

print("Evaluation Accuracy:", accuracy)

print(
    "\nEvaluation Accuracy:",
    f"{accuracy * 100:.2f}%"
)