import cv2
import numpy as np


# ==========================================
# UNIVERSAL IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):
    """
    Preprocesses both digital and photographed
    mathematical symbols for the CNN.

    Input:
        PIL image or NumPy image

    Output:
        1 x 64 x 64 x 1 normalized image
    """

    # ======================================
    # 1. Convert input to NumPy array
    # ======================================

    image = np.array(image)


    # ======================================
    # 2. Convert to grayscale
    # ======================================

    if len(image.shape) == 3:

        # RGB image
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_RGB2GRAY
        )

    else:

        gray = image.copy()


    # ======================================
    # 3. Normalize lighting
    # ======================================

    # CLAHE improves images captured under
    # uneven lighting or shadows.

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    gray = clahe.apply(gray)


    # ======================================
    # 4. Remove small noise
    # ======================================

    gray = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )


    # ======================================
    # 5. Adaptive threshold
    # ======================================

    # Works better than a single global
    # threshold for photographed paper.

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        10
    )


    # ======================================
    # 6. Morphological cleanup
    # ======================================

    kernel = np.ones(
        (3, 3),
        np.uint8
    )

    # Remove tiny noise
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    # Connect nearby parts of handwriting
    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )


    # ======================================
    # 7. Find connected components
    # ======================================

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )


    image_height, image_width = binary.shape

    image_area = (
        image_height * image_width
    )


    # ======================================
    # 8. Select meaningful components
    # ======================================

    valid_components = []

    for i in range(1, num_labels):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]

        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]

        area = stats[
            i,
            cv2.CC_STAT_AREA
        ]

        # Ignore extremely small noise
        minimum_area = max(
            15,
            int(image_area * 0.00005)
        )

        if area < minimum_area:
            continue


        # Ignore components touching the
        # photograph/image boundary.
        #
        # This helps remove large background
        # regions and shadows.

        touches_border = (
            x <= 1
            or
            y <= 1
            or
            x + w >= image_width - 1
            or
            y + h >= image_height - 1
        )

        if touches_border:
            continue


        valid_components.append(i)


    # ======================================
    # 9. Create cleaned symbol mask
    # ======================================

    cleaned = np.zeros_like(
        binary
    )


    if valid_components:

        # Calculate total bounding area of
        # valid components.

        boxes = []

        for i in valid_components:

            x = stats[
                i,
                cv2.CC_STAT_LEFT
            ]

            y = stats[
                i,
                cv2.CC_STAT_TOP
            ]

            w = stats[
                i,
                cv2.CC_STAT_WIDTH
            ]

            h = stats[
                i,
                cv2.CC_STAT_HEIGHT
            ]

            boxes.append(
                (x, y, w, h)
            )


        # Find overall bounding box.
        #
        # This allows symbols such as "="
        # to keep both horizontal strokes.

        min_x = min(
            box[0]
            for box in boxes
        )

        min_y = min(
            box[1]
            for box in boxes
        )

        max_x = max(
            box[0] + box[2]
            for box in boxes
        )

        max_y = max(
            box[1] + box[3]
            for box in boxes
        )


        overall_width = (
            max_x - min_x
        )

        overall_height = (
            max_y - min_y
        )


        # Keep components that are reasonably
        # close to the main symbol area.
        #
        # This prevents distant background noise
        # from being included.

        margin_x = max(
            30,
            int(overall_width * 0.5)
        )

        margin_y = max(
            30,
            int(overall_height * 0.5)
        )


        expanded_x1 = max(
            0,
            min_x - margin_x
        )

        expanded_y1 = max(
            0,
            min_y - margin_y
        )

        expanded_x2 = min(
            image_width,
            max_x + margin_x
        )

        expanded_y2 = min(
            image_height,
            max_y + margin_y
        )


        for i in valid_components:

            x = stats[
                i,
                cv2.CC_STAT_LEFT
            ]

            y = stats[
                i,
                cv2.CC_STAT_TOP
            ]

            w = stats[
                i,
                cv2.CC_STAT_WIDTH
            ]

            h = stats[
                i,
                cv2.CC_STAT_HEIGHT
            ]


            component_center_x = (
                x + w / 2
            )

            component_center_y = (
                y + h / 2
            )


            if (
                expanded_x1
                <= component_center_x
                <= expanded_x2
                and
                expanded_y1
                <= component_center_y
                <= expanded_y2
            ):

                cleaned[
                    labels == i
                ] = 255


    # ======================================
    # 10. Fallback
    # ======================================

    # If no suitable component was found,
    # use the threshold image.

    if cv2.countNonZero(cleaned) < 20:

        cleaned = binary


    # ======================================
    # 11. Find final symbol bounding box
    # ======================================

    points = cv2.findNonZero(
        cleaned
    )


    if points is not None:

        x, y, w, h = cv2.boundingRect(
            points
        )

        # Padding around symbol
        padding = max(
            10,
            int(max(w, h) * 0.20)
        )

        x1 = max(
            0,
            x - padding
        )

        y1 = max(
            0,
            y - padding
        )

        x2 = min(
            cleaned.shape[1],
            x + w + padding
        )

        y2 = min(
            cleaned.shape[0],
            y + h + padding
        )

        cleaned = cleaned[
            y1:y2,
            x1:x2
        ]


    # ======================================
    # 12. Make square canvas
    # ======================================

    height, width = cleaned.shape

    size = max(
        height,
        width
    )


    square = np.zeros(
        (size, size),
        dtype=np.uint8
    )


    # Center symbol
    y_offset = (
        size - height
    ) // 2

    x_offset = (
        size - width
    ) // 2


    square[
        y_offset:y_offset + height,
        x_offset:x_offset + width
    ] = cleaned


    # ======================================
    # 13. Resize to 64 × 64
    # ======================================

    square = cv2.resize(
        square,
        (64, 64),
        interpolation=cv2.INTER_AREA
    )


    # ======================================
    # 14. Convert to CNN format
    # ======================================

    # Current:
    # background = 0
    # symbol     = 255
    #
    # Dataset:
    # background = 255
    # symbol     = 0

    square = 255 - square


    # ======================================
    # 15. Normalize
    # ======================================

    square = (
        square.astype(
            np.float32
        ) / 255.0
    )


    # ======================================
    # 16. Add channel dimension
    # ======================================

    square = np.expand_dims(
        square,
        axis=-1
    )


    # ======================================
    # 17. Add batch dimension
    # ======================================

    square = np.expand_dims(
        square,
        axis=0
    )


    return square