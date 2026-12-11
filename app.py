import os
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2

from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "brain_tumor_model_class_weighted.keras"

IMG_SIZE = 224

# Verified independent test accuracy from evaluate.py
TEST_ACCURACY = 89.44

CLASS_NAMES = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        text-align: center;
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        margin-bottom: 30px;
    }

    .result-box {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #ddd;
        text-align: center;
        margin-top: 10px;
    }

    .result-title {
        font-size: 16px;
        font-weight: 600;
    }

    .result-value {
        font-size: 28px;
        font-weight: 700;
    }

    .section-title {
        font-size: 24px;
        font-weight: 650;
        margin-top: 25px;
        margin-bottom: 15px;
    }

    .info-card {
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #ddd;
        margin-bottom: 10px;
    }

    .footer {
        text-align: center;
        margin-top: 40px;
        padding-top: 15px;
        border-top: 1px solid #ddd;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_brain_model():

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return load_model(MODEL_PATH)


try:

    model = load_brain_model()

except Exception as e:

    st.error(
        "Unable to load the trained model."
    )

    st.exception(e)

    st.stop()


# ============================================================
# VALIDATE MODEL OUTPUT
# ============================================================

if model.output_shape[-1] != len(CLASS_NAMES):

    st.error(
        "Model output does not match the expected "
        "number of classes."
    )

    st.write(
        "Expected classes:",
        len(CLASS_NAMES)
    )

    st.write(
        "Model outputs:",
        model.output_shape[-1]
    )

    st.stop()


# ============================================================
# FIND MOBILENETV2 BASE MODEL
# ============================================================

base_model = None

for layer in model.layers:

    if (
        isinstance(layer, tf.keras.Model)
        and "mobilenetv2" in layer.name.lower()
    ):

        base_model = layer

        break


if base_model is None:

    st.error(
        "MobileNetV2 base model was not found."
    )

    st.stop()


# ============================================================
# FIND LAST CONVOLUTIONAL LAYER
# ============================================================

last_conv_layer = None

for layer in reversed(base_model.layers):

    if isinstance(
        layer,
        tf.keras.layers.Conv2D
    ):

        last_conv_layer = layer

        break


if last_conv_layer is None:

    st.error(
        "No convolutional layer was found for Grad-CAM."
    )

    st.stop()


# ============================================================
# DISPLAY MODEL INFORMATION
# ============================================================

# ============================================================
# CREATE GRAD-CAM MODELS
# ============================================================

# Stage 1:
# MobileNetV2 input -> target convolutional layer

gradcam_base_model = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=last_conv_layer.output
)


# Stage 2:
# Target convolutional layer -> MobileNetV2 output

gradcam_feature_model = tf.keras.models.Model(
    inputs=last_conv_layer.output,
    outputs=base_model.output
)


# ============================================================
# GRAD-CAM FUNCTION
# ============================================================

def generate_gradcam(
    image_input,
    predicted_index
):

    with tf.GradientTape() as tape:

        # ----------------------------------------------------
        # Get convolutional feature maps
        # ----------------------------------------------------

        conv_outputs = gradcam_base_model(
            image_input,
            training=False
        )


        # ----------------------------------------------------
        # Watch feature maps for gradients
        # ----------------------------------------------------

        tape.watch(
            conv_outputs
        )


        # ----------------------------------------------------
        # Continue through MobileNetV2
        # ----------------------------------------------------

        base_output = gradcam_feature_model(
            conv_outputs,
            training=False
        )


        # ----------------------------------------------------
        # Classifier
        # ----------------------------------------------------

        x = base_output


        x = model.get_layer(
            "global_average_pooling"
        )(x)


        x = model.get_layer(
            "dense_128"
        )(x)


        # ----------------------------------------------------
        # Disable dropout during inference
        # ----------------------------------------------------

        x = model.get_layer(
            "dropout"
        )(
            x,
            training=False
        )


        predictions = model.get_layer(
            "predictions"
        )(x)


        # ----------------------------------------------------
        # Score of predicted class
        # ----------------------------------------------------

        class_score = predictions[
            :,
            predicted_index
        ]


    # --------------------------------------------------------
    # Calculate gradients
    # --------------------------------------------------------

    grads = tape.gradient(
        class_score,
        conv_outputs
    )


    if grads is None:

        return None


    # --------------------------------------------------------
    # Global average pooling
    # --------------------------------------------------------

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(1, 2)
    )


    # --------------------------------------------------------
    # Remove batch dimension
    # --------------------------------------------------------

    conv_outputs = conv_outputs[0]

    pooled_grads = pooled_grads[0]


    # --------------------------------------------------------
    # Weight feature maps
    # --------------------------------------------------------

    heatmap = (
        conv_outputs
        @ pooled_grads[..., tf.newaxis]
    )


    # --------------------------------------------------------
    # Remove extra dimension
    # --------------------------------------------------------

    heatmap = tf.squeeze(
        heatmap
    )


    # --------------------------------------------------------
    # ReLU
    # --------------------------------------------------------

    heatmap = tf.maximum(
        heatmap,
        0
    )


    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    max_value = tf.reduce_max(
        heatmap
    )


    if float(max_value.numpy()) == 0:

        return np.zeros(
            (7, 7),
            dtype=np.float32
        )


    heatmap = heatmap / (
        max_value + 1e-8
    )


    return heatmap.numpy()


# ============================================================
# CREATE GRAD-CAM OVERLAY
# ============================================================

def create_overlay(
    original_image,
    heatmap
):

    # --------------------------------------------------------
    # Convert heatmap to uint8
    # --------------------------------------------------------

    heatmap_uint8 = np.uint8(
        255 * heatmap
    )


    # --------------------------------------------------------
    # Resize heatmap
    # --------------------------------------------------------

    heatmap_resized = cv2.resize(
        heatmap_uint8,
        (IMG_SIZE, IMG_SIZE)
    )


    # --------------------------------------------------------
    # Apply color map
    # --------------------------------------------------------

    heatmap_color = cv2.applyColorMap(
        heatmap_resized,
        cv2.COLORMAP_JET
    )


    # --------------------------------------------------------
    # Resize original image
    # --------------------------------------------------------

    original_resized = cv2.resize(
        original_image,
        (IMG_SIZE, IMG_SIZE)
    )


    # --------------------------------------------------------
    # Create overlay
    # --------------------------------------------------------

    overlay = cv2.addWeighted(
        original_resized,
        0.6,
        heatmap_color,
        0.4,
        0
    )


    return overlay


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🧠 About the Model")

    st.write(
        "This application uses a fine-tuned "
        "MobileNetV2 model for four-class "
        "brain MRI classification."
    )

    st.divider()

    st.subheader("Model Details")

    st.write(
        "**Architecture:** MobileNetV2"
    )

    st.write(
        "**Transfer Learning:** ImageNet"
    )

    st.write(
        "**Input Size:** 224 × 224 × 3"
    )

    st.write(
        "**Classes:** 4"
    )

    st.write(
        "**Test Images:** 1600"
    )

    st.write(
        f"**Test Accuracy:** {TEST_ACCURACY:.2f}%"
    )

    st.write(
        f"**Grad-CAM Layer:** "
        f"{last_conv_layer.name}"
    )

    st.divider()

    st.subheader("Classes")

    st.write("🧠 Glioma")
    st.write("🧠 Meningioma")
    st.write("✅ No Tumor")
    st.write("🧠 Pituitary")


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🧠 Brain Tumor Detection System'
    '</div>',
    unsafe_allow_html=True
)


st.markdown(
    '<div class="subtitle">'
    'AI-powered brain MRI classification using '
    'MobileNetV2 and Grad-CAM explainability'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# PROJECT OVERVIEW
# ============================================================

info_col1, info_col2, info_col3, info_col4 = st.columns(4)


with info_col1:

    st.metric(
        "Model",
        "MobileNetV2"
    )


with info_col2:

    st.metric(
        "Classes",
        "4"
    )


with info_col3:

    st.metric(
        "Input Size",
        "224 × 224"
    )


with info_col4:

    st.metric(
        "Test Accuracy",
        f"{TEST_ACCURACY:.2f}%"
    )


# ============================================================
# UPLOAD SECTION
# ============================================================

st.markdown(
    '<div class="section-title">'
    '📤 Upload MRI Image'
    '</div>',
    unsafe_allow_html=True
)


uploaded_file = st.file_uploader(

    "Choose a brain MRI image",

    type=[
        "jpg",
        "jpeg",
        "png",
        "bmp",
        "webp"
    ],

    help=(
        "Upload a JPG, JPEG, PNG, BMP, or WEBP "
        "brain MRI image."
    )
)


# ============================================================
# IMAGE PROCESSING
# ============================================================

if uploaded_file is not None:

    # --------------------------------------------------------
    # Load uploaded image
    # --------------------------------------------------------

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

    except Exception as e:

        st.error(
            "Unable to read the uploaded image."
        )

        st.exception(e)

        st.stop()


    image_array = np.array(
        image
    )


    # --------------------------------------------------------
    # Resize image
    # --------------------------------------------------------

    resized_image = cv2.resize(
        image_array,
        (IMG_SIZE, IMG_SIZE)
    )


    # --------------------------------------------------------
    # MobileNetV2 preprocessing
    # --------------------------------------------------------

    processed_image = preprocess_input(
        resized_image.astype(
            np.float32
        )
    )


    # --------------------------------------------------------
    # Add batch dimension
    # --------------------------------------------------------

    model_input = np.expand_dims(
        processed_image,
        axis=0
    )


    # ========================================================
    # IMAGE PREVIEW
    # ========================================================

    st.markdown(
        '<div class="section-title">'
        '📷 MRI Image'
        '</div>',
        unsafe_allow_html=True
    )


    image_col1, image_col2 = st.columns(
        [1, 1]
    )


    with image_col1:

        st.image(
            image,
            caption="Uploaded MRI",
            width="stretch"
        )


    with image_col2:

        st.info(
            "Image successfully loaded.\n\n"
            "The image will be resized to "
            "224 × 224 pixels and processed "
            "using MobileNetV2 preprocessing."
        )


    # ========================================================
    # PREDICT BUTTON
    # ========================================================

    predict_button = st.button(
        "🔍 Analyze MRI",
        type="primary",
        width="stretch"
    )


    # ========================================================
    # PREDICTION
    # ========================================================

    if predict_button:

        with st.spinner(
            "Analyzing MRI image..."
        ):

            prediction = model.predict(
                model_input,
                verbose=0
            )


        # ----------------------------------------------------
        # Get predicted class
        # ----------------------------------------------------

        predicted_index = int(
            np.argmax(
                prediction[0]
            )
        )


        predicted_class = CLASS_NAMES[
            predicted_index
        ]


        confidence = (
            prediction[0][
                predicted_index
            ] * 100
        )


        # ====================================================
        # RESULT
        # ====================================================

        st.markdown(
            '<div class="section-title">'
            '🎯 Prediction Result'
            '</div>',
            unsafe_allow_html=True
        )


        result_col1, result_col2 = st.columns(2)


        with result_col1:

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-title">
                        Predicted Class
                    </div>
                    <div class="result-value">
                        {predicted_class}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


        with result_col2:

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-title">
                        Confidence
                    </div>
                    <div class="result-value">
                        {confidence:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


        # ====================================================
        # CLASS PROBABILITIES
        # ====================================================

        st.markdown(
            '<div class="section-title">'
            '📊 Class Probabilities'
            '</div>',
            unsafe_allow_html=True
        )


        probabilities = {}


        for i, class_name in enumerate(
            CLASS_NAMES
        ):

            probabilities[class_name] = (
                float(
                    prediction[0][i] * 100
                )
            )


        st.bar_chart(
            probabilities
        )


        # ====================================================
        # PROBABILITY DETAILS
        # ====================================================

        probability_col1, probability_col2 = st.columns(
            [1, 1]
        )


        with probability_col1:

            for (
                class_name,
                probability
            ) in probabilities.items():

                st.write(
                    f"**{class_name}:** "
                    f"{probability:.2f}%"
                )


        with probability_col2:

            st.info(
                "The probabilities represent "
                "the model's predicted scores for "
                "each of the four classes."
            )


        # ====================================================
        # GRAD-CAM
        # ====================================================

        st.markdown(
            '<div class="section-title">'
            '🔥 Grad-CAM Explainability'
            '</div>',
            unsafe_allow_html=True
        )


        st.write(
            "Grad-CAM highlights image regions "
            "that contributed to the predicted class."
        )


        with st.spinner(
            "Generating Grad-CAM visualization..."
        ):

            heatmap = generate_gradcam(
                model_input,
                predicted_index
            )


        if heatmap is None:

            st.error(
                "Unable to generate Grad-CAM."
            )

        else:

            # ------------------------------------------------
            # Convert RGB -> BGR for OpenCV overlay
            # ------------------------------------------------

            original_bgr = cv2.cvtColor(
                resized_image,
                cv2.COLOR_RGB2BGR
            )


            # ------------------------------------------------
            # Create overlay
            # ------------------------------------------------

            overlay = create_overlay(
                original_bgr,
                heatmap
            )


            # ------------------------------------------------
            # Convert BGR -> RGB for Streamlit
            # ------------------------------------------------

            overlay_rgb = cv2.cvtColor(
                overlay,
                cv2.COLOR_BGR2RGB
            )


            grad_col1, grad_col2 = st.columns(2)


            with grad_col1:

                st.image(
                    resized_image,
                    caption="Processed MRI",
                    width="stretch"
                )


            with grad_col2:

                st.image(
                    overlay_rgb,
                    caption=(
                        "Grad-CAM: "
                        "Prediction-influencing regions"
                    ),
                    width="stretch"
                )


        # ====================================================
        # FINAL MESSAGE
        # ====================================================

        if predicted_class == "No Tumor":

            st.success(
                f"Prediction: {predicted_class} "
                f"({confidence:.2f}% confidence)"
            )

        else:

            st.warning(
                f"Prediction: {predicted_class} "
                f"({confidence:.2f}% confidence)"
            )


        # ====================================================
        # DISCLAIMER
        # ====================================================

        st.warning(
            "⚠️ Educational / Research Disclaimer: "
            "This application is intended for educational "
            "and research purposes only. It is not a medical "
            "diagnostic tool and should not replace evaluation "
            "by a qualified healthcare professional. "
            "Grad-CAM is a visualization aid and should not "
            "be interpreted as definitive medical evidence."
        )


else:

    # ========================================================
    # NO IMAGE UPLOADED
    # ========================================================

    st.info(
        "👆 Upload a brain MRI image above "
        "to begin the analysis."
    )


# ============================================================
# PROJECT INFORMATION
# ============================================================

st.markdown(
    '<div class="section-title">'
    'ℹ️ About This Project'
    '</div>',
    unsafe_allow_html=True
)


about_col1, about_col2 = st.columns(2)


with about_col1:

    st.write(
        """
        **Brain Tumor Detection** is a deep learning
        image-classification project designed to classify
        brain MRI images into four categories:

        - Glioma
        - Meningioma
        - No Tumor
        - Pituitary
        """
    )


with about_col2:

    st.write(
        """
        The system uses **MobileNetV2 transfer learning**
        with class-weighted fine-tuning. Grad-CAM is used
        to provide visual explanations of regions that
        influence the model prediction.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        🧠 Brain Tumor Detection |
        MobileNetV2 Transfer Learning |
        Class Weighting |
        Grad-CAM
    </div>
    """,
    unsafe_allow_html=True
)