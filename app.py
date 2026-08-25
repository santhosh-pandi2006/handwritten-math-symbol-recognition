import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

from preprocess import preprocess_image


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Math Symbol Recognition",
    page_icon="✏️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>

    /* Main title */
    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    /* Subtitle */
    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #666;
        margin-bottom: 30px;
    }

    /* Prediction box */
    .prediction-box {
    padding: 30px;
    border-radius: 18px;
    text-align: center;
    border: 1px solid #ddd;
    margin-top: 15px;
    background-color: #f8fafc;
}

.prediction-symbol {
    font-size: 80px;
    font-weight: bold;
    margin: 15px;
}

.confidence-text {
    font-size: 22px;
    font-weight: 600;
}

    .prediction-symbol {
        font-size: 70px;
        font-weight: bold;
        margin: 10px;
    }

    .confidence-text {
        font-size: 22px;
        font-weight: 600;
    }

    /* Section headings */
    .section-title {
        font-size: 24px;
        font-weight: 600;
        margin-top: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# CLASS NAMES
# MUST MATCH THE MODEL'S TRAINING ORDER
# =========================================================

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


# =========================================================
# LOAD MODEL
# =========================================================

@st.cache_resource
def load_model():

    model = tf.keras.models.load_model(
        r"model\best_model.keras"
    )

    return model


model = load_model()


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.header("📌 About the Project")

    st.write(
        """
        This application uses a **Convolutional Neural
        Network (CNN)** to identify handwritten
        mathematical symbols.
        """
    )

    st.divider()

    st.subheader("🧠 Model")

    st.write("Architecture: CNN")
    st.write("Input Size: 64 × 64")
    st.write("Output Classes: 16")
    st.write("Evaluation Accuracy: 98.12%")

    st.divider()

    st.subheader("🔢 Supported Symbols")

    st.write(
        """
        `0 1 2 3 4 5 6 7 8 9`

        `+  −  ×  ÷  =  .`
        """
    )

    st.divider()

    st.caption(
        "Handwritten Mathematical Symbol Recognition"
    )


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-title">'
    '✏️ Handwritten Mathematical Symbol Recognition'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'CNN-based recognition of digital and photographed '
    'handwritten mathematical symbols'
    '</div>',
    unsafe_allow_html=True
)


# =========================================================
# INTRODUCTION
# =========================================================

st.info(
    """
    📌 **How it works**

    Upload an image containing a single mathematical
    symbol. The system preprocesses the image, converts
    it into a 64×64 format, and uses a CNN model to
    predict the symbol.
    """
)


# =========================================================
# UPLOAD SECTION
# =========================================================

st.markdown(
    '<div class="section-title">📤 Upload Symbol</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload a digital or photographed handwritten symbol",
    type=["jpg", "jpeg", "png"],
    help="Upload an image containing one mathematical symbol."
)


# =========================================================
# MAIN APPLICATION
# =========================================================

if uploaded_file is not None:

    # -----------------------------------------------------
    # OPEN IMAGE
    # -----------------------------------------------------

    image = Image.open(
        uploaded_file
    )


    # -----------------------------------------------------
    # IMAGE INFORMATION
    # -----------------------------------------------------

    st.caption(
        f"File: {uploaded_file.name} | "
        f"Original size: {image.size[0]} × {image.size[1]}"
    )


    # -----------------------------------------------------
    # ORIGINAL + PREPROCESSED IMAGES
    # -----------------------------------------------------

    col1, col2 = st.columns(2)


    with col1:

        st.subheader("🖼️ Original Image")

        st.image(
            image,
            use_container_width=True
        )


    # -----------------------------------------------------
    # PREPROCESS IMAGE
    # -----------------------------------------------------

    try:

        processed_image = preprocess_image(
            image
        )

    except Exception as e:

        st.error(
            f"Image preprocessing failed: {e}"
        )

        st.stop()


    with col2:

        st.subheader("🔍 Preprocessed Image")

        st.image(
            processed_image[0].squeeze(),
            width=300,
            clamp=True
        )

        st.caption(
            "64 × 64 normalized image supplied to the CNN"
        )


    st.divider()


    # =====================================================
    # PREDICTION
    # =====================================================

    predictions = model.predict(
        processed_image,
        verbose=0
    )[0]


    predicted_index = np.argmax(
        predictions
    )

    predicted_symbol = display_names[
        predicted_index
    ]

    confidence = (
        predictions[predicted_index] * 100
    )


    # =====================================================
    # RESULT
    # =====================================================

    st.subheader("🎯 Recognition Result")


    result_col1, result_col2 = st.columns(
        [1, 2]
    )


    with result_col1:

     st.markdown(
        f"""
<div class="prediction-box">
    <div>Predicted Symbol</div>
    <div class="prediction-symbol">{predicted_symbol}</div>
    <div class="confidence-text">{confidence:.2f}% Confidence</div>
</div>
""",
        unsafe_allow_html=True
    )
    with result_col2:

        st.subheader("🏆 Top 3 Predictions")


        top_indices = np.argsort(
            predictions
        )[-3:][::-1]


        for rank, index in enumerate(
            top_indices,
            start=1
        ):

            symbol = display_names[index]

            probability = (
                predictions[index] * 100
            )

            st.write(
                f"**{rank}. {symbol}** — "
                f"{probability:.2f}%"
            )

            st.progress(
                float(predictions[index])
            )


    # =====================================================
    # CONFIDENCE MESSAGE
    # =====================================================

    st.divider()

    if confidence >= 90:

        st.success(
            f"✅ The model is highly confident that "
            f"the symbol is **{predicted_symbol}**."
        )

    elif confidence >= 60:

        st.info(
            f"ℹ️ The model predicts **{predicted_symbol}**, "
            f"but the confidence is moderate."
        )

    else:

        st.warning(
            """
            ⚠️ The model has low confidence.

            Try uploading a clearer image containing
            one centered mathematical symbol.
            """
        )


    # =====================================================
    # NEW IMAGE BUTTON
    # =====================================================

    




else:

    # =====================================================
    # EMPTY STATE
    # =====================================================

    st.markdown(
        """
        <div style="
            text-align:center;
            padding:50px;
            border:2px dashed #ccc;
            border-radius:15px;
            margin-top:20px;
        ">

        <div style="font-size:55px;">
        📷
        </div>

        <h3>
        Upload an image to begin
        </h3>

        <p>
        Supported formats: JPG, JPEG, PNG
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "Developed using Python, TensorFlow, OpenCV and Streamlit"
)