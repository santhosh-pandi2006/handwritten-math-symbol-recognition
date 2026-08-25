import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report
)

# ==========================================
# SETTINGS
# ==========================================

EVAL_DIR = r"dataset\archive (5)\eval"

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32

MODEL_PATH = r"model\best_model.keras"


# ==========================================
# CLASS INFORMATION
# ==========================================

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

# Labels displayed in graphs and reports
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
# LOAD EVALUATION DATASET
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


eval_dataset = eval_dataset.map(
    normalize,
    num_parallel_calls=tf.data.AUTOTUNE
)

eval_dataset = eval_dataset.prefetch(
    tf.data.AUTOTUNE
)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print("\nLoading trained model...")

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ==========================================
# MODEL EVALUATION
# ==========================================

print("\nEvaluating model...")

loss, accuracy = model.evaluate(
    eval_dataset,
    verbose=1
)

print("\n==========================================")
print("MODEL PERFORMANCE")
print("==========================================")

print(f"Loss     : {loss:.4f}")
print(f"Accuracy : {accuracy * 100:.2f}%")


# ==========================================
# GENERATE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

y_true = []
y_pred = []

for images, labels in eval_dataset:

    # Model predictions
    predictions = model.predict(
        images,
        verbose=0
    )

    # Convert one-hot labels to class numbers
    true_classes = np.argmax(
        labels.numpy(),
        axis=1
    )

    # Convert prediction probabilities to class numbers
    predicted_classes = np.argmax(
        predictions,
        axis=1
    )

    # Store results
    y_true.extend(
        true_classes.tolist()
    )

    y_pred.extend(
        predicted_classes.tolist()
    )


# Convert lists to NumPy arrays
y_true = np.array(y_true)
y_pred = np.array(y_pred)


print("\nNumber of actual labels:", len(y_true))
print("Number of predictions:", len(y_pred))


# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

print(cm)


# ==========================================
# DISPLAY CONFUSION MATRIX
# ==========================================

plt.figure(
    figsize=(12, 10)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=display_names,
    yticklabels=display_names
)

plt.title(
    "Confusion Matrix - Handwritten Mathematical Symbols"
)

plt.xlabel(
    "Predicted Symbol"
)

plt.ylabel(
    "Actual Symbol"
)

plt.tight_layout()

plt.savefig(
    "model/confusion_matrix.png",
    dpi=300
)

plt.show()


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

report = classification_report(
    y_true,
    y_pred,
    target_names=display_names,
    digits=4
)

print(report)


# ==========================================
# PER-CLASS ACCURACY
# ==========================================

print("\n==========================================")
print("PER-CLASS ACCURACY")
print("==========================================")

for i, symbol in enumerate(display_names):

    total = np.sum(
        y_true == i
    )

    correct = np.sum(
        (y_true == i) &
        (y_pred == i)
    )

    if total > 0:

        class_accuracy = (
            correct / total
        ) * 100

        print(
            f"{symbol:>3} : "
            f"{class_accuracy:.2f}%"
        )


# ==========================================
# ERROR ANALYSIS
# ==========================================

print("\n==========================================")
print("ERROR ANALYSIS")
print("==========================================")

total_images = len(y_true)

correct_predictions = np.sum(
    y_true == y_pred
)

incorrect_predictions = np.sum(
    y_true != y_pred
)

print(
    "Total evaluation images:",
    total_images
)

print(
    "Correct predictions:",
    correct_predictions
)

print(
    "Incorrect predictions:",
    incorrect_predictions
)

print(
    "Overall accuracy:",
    f"{(correct_predictions / total_images) * 100:.2f}%"
)


# ==========================================
# MOST COMMON CONFUSIONS
# ==========================================

print("\n==========================================")
print("MOST COMMON CONFUSIONS")
print("==========================================")

confusion_pairs = []

for actual in range(len(display_names)):

    for predicted in range(len(display_names)):

        if actual != predicted:

            count = cm[actual][predicted]

            if count > 0:

                confusion_pairs.append(
                    (
                        count,
                        display_names[actual],
                        display_names[predicted]
                    )
                )


confusion_pairs.sort(
    reverse=True
)


if confusion_pairs:

    for count, actual, predicted in confusion_pairs[:10]:

        print(
            f"Actual '{actual}' "
            f"→ Predicted '{predicted}': "
            f"{count} images"
        )

else:

    print("No misclassifications found.")


print("\n==========================================")
print("EVALUATION COMPLETED")
print("==========================================")