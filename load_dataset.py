import tensorflow as tf

# Dataset paths
TRAIN_DIR = r"dataset\archive (5)\train"
EVAL_DIR = r"dataset\archive (5)\eval"

# Image settings
IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32

# Load training dataset
train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="categorical",
    color_mode="grayscale",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)

# Load evaluation dataset
eval_dataset = tf.keras.utils.image_dataset_from_directory(
    EVAL_DIR,
    labels="inferred",
    label_mode="categorical",
    color_mode="grayscale",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nClasses:")
print(train_dataset.class_names)

print("\nNumber of classes:")
print(len(train_dataset.class_names))

# Get one batch
images, labels = next(iter(train_dataset))

print("\nImage batch shape:")
print(images.shape)

print("\nLabel batch shape:")
print(labels.shape)

print("\nPixel range BEFORE normalization:")
print("Minimum:", tf.reduce_min(images).numpy())
print("Maximum:", tf.reduce_max(images).numpy())