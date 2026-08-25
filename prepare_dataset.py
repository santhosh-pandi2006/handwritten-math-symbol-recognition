import tensorflow as tf

# ==========================================
# SETTINGS
# ==========================================

TRAIN_DIR = r"dataset\archive (5)\train"
EVAL_DIR = r"dataset\archive (5)\eval"

IMAGE_SIZE = (64, 64)
BATCH_SIZE = 32


# ==========================================
# TRAINING CLASSES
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


# ==========================================
# EVALUATION CLASSES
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
# NORMALIZATION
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
# DISPLAY INFORMATION
# ==========================================

print("\n==========================================")
print("DATASET PREPARATION COMPLETE")
print("==========================================")

print("\nNumber of classes:", len(train_classes))

print("\nClass mapping:")

for i in range(len(train_classes)):

    print(
        f"{i:2} : "
        f"{train_classes[i]:15} -> "
        f"{display_names[i]}"
    )


print("\nImage size:", IMAGE_SIZE)

print("Image channels: 1")

print("Pixel range: 0.0 - 1.0")


# ==========================================
# VERIFY TRAINING DATA
# ==========================================

images, labels = next(iter(train_dataset))

print("\nSample training batch:")

print("Images:", images.shape)

print("Labels:", labels.shape)

print(
    "Pixel minimum:",
    tf.reduce_min(images).numpy()
)

print(
    "Pixel maximum:",
    tf.reduce_max(images).numpy()
)


# ==========================================
# VERIFY EVALUATION DATA
# ==========================================

eval_images, eval_labels = next(iter(eval_dataset))

print("\nSample evaluation batch:")

print("Images:", eval_images.shape)

print("Labels:", eval_labels.shape)