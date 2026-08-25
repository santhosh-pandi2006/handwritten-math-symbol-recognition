import os
from PIL import Image

DATASET_PATH = r"dataset\archive (5)\train"

# Classes that we want for our project
wanted_classes = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "plus",
    "minus",
    "times",
    "div",
    "equal",
    "decimal"
]

print("=" * 50)
print("HANDWRITTEN MATH SYMBOL DATASET")
print("=" * 50)

print("\nSelected Classes:")
print(wanted_classes)

print("\nNumber of classes:", len(wanted_classes))

print("\nImage counts:")
print("-" * 50)

for class_name in wanted_classes:

    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.exists(class_path):
        print(f"{class_name}: FOLDER NOT FOUND")
        continue

    images = [
        file for file in os.listdir(class_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    print(f"{class_name:10} : {len(images)} images")

print("\nChecking image dimensions...")
print("-" * 50)

for class_name in wanted_classes:

    class_path = os.path.join(DATASET_PATH, class_name)

    if not os.path.exists(class_path):
        continue

    images = [
        file for file in os.listdir(class_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if images:
        image_path = os.path.join(class_path, images[0])
        image = Image.open(image_path)

        print(
            f"{class_name:10} : "
            f"{image.size} | "
            f"Mode: {image.mode}"
        )