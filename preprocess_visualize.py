import tensorflow as tf
import matplotlib.pyplot as plt

# Dataset path
TRAIN_DIR = r"dataset\archive (5)\train"

# Settings
IMAGE_SIZE = (64, 64)
BATCH_SIZE = 16

# Load dataset
dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    labels="inferred",
    label_mode="categorical",
    color_mode="grayscale",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=42
)

# Get class names
class_names = dataset.class_names

print("Classes:")
print(class_names)

# Get one batch
images, labels = next(iter(dataset))

print("\nOriginal batch shape:")
print(images.shape)

print("\nOriginal pixel range:")
print("Minimum:", tf.reduce_min(images).numpy())
print("Maximum:", tf.reduce_max(images).numpy())

# Normalize pixels from 0-255 to 0-1
images_normalized = images / 255.0

print("\nAfter normalization:")
print("Minimum:", tf.reduce_min(images_normalized).numpy())
print("Maximum:", tf.reduce_max(images_normalized).numpy())

# Display images
plt.figure(figsize=(12, 8))

for i in range(min(16, len(images))):
    plt.subplot(4, 4, i + 1)

    plt.imshow(
        images_normalized[i].numpy().squeeze(),
        cmap="gray"
    )

    label_index = tf.argmax(labels[i]).numpy()
    plt.title(class_names[label_index])
    plt.axis("off")

plt.tight_layout()
plt.show()