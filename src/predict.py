import os
import sys
import cv2
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "brain_tumor_model_class_weighted.keras"

IMG_SIZE = 224

OUTPUT_PATH = "prediction_gradcam.jpg"

CLASS_NAMES = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

VALID_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)


# ============================================================
# HEADER
# ============================================================

print("\n==========================================")
print("       BRAIN TUMOR DETECTION SYSTEM")
print("==========================================")


# ============================================================
# CHECK MODEL FILE
# ============================================================

print("\nLoading trained model...")

if not os.path.exists(MODEL_PATH):

    print("\nERROR: Model file not found!")
    print("Expected:", MODEL_PATH)

    sys.exit(1)


model = load_model(MODEL_PATH)

print("Model Loaded Successfully!")

print(
    "\nModel Input Shape :",
    model.input_shape
)

print(
    "Model Output Shape:",
    model.output_shape
)


# ============================================================
# CHECK MODEL OUTPUT
# ============================================================

if model.output_shape[-1] != len(CLASS_NAMES):

    print(
        "\nERROR: Model output does not match "
        "the number of classes!"
    )

    print(
        "Model outputs :",
        model.output_shape[-1]
    )

    print(
        "Expected       :",
        len(CLASS_NAMES)
    )

    sys.exit(1)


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

    print(
        "\nERROR: MobileNetV2 base model not found!"
    )

    sys.exit(1)


print(
    "\nMobileNetV2 Base Model:",
    base_model.name
)


# ============================================================
# FIND GRAD-CAM TARGET LAYER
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

    print(
        "\nERROR: Convolutional layer "
        "for Grad-CAM not found!"
    )

    sys.exit(1)


print(
    "Grad-CAM Target Layer:",
    last_conv_layer.name
)


# ============================================================
# IMAGE SELECTION
# ============================================================

print("\n==========================================")
print("             IMAGE SELECTION")
print("==========================================")


image_path = input(
    "\nEnter MRI image path: "
).strip()


# Remove surrounding quotes from pasted Windows paths

image_path = image_path.strip('"').strip("'")


# ============================================================
# CHECK IMAGE PATH
# ============================================================

if not os.path.exists(image_path):

    print("\nERROR: Image file not found!")
    print("Path:", image_path)

    sys.exit(1)


if not image_path.lower().endswith(
    VALID_EXTENSIONS
):

    print(
        "\nERROR: Unsupported image format!"
    )

    print(
        "Supported formats:",
        ", ".join(VALID_EXTENSIONS)
    )

    sys.exit(1)


# ============================================================
# LOAD IMAGE
# ============================================================

original_image = cv2.imread(
    image_path
)


if original_image is None:

    print(
        "\nERROR: Could not read image!"
    )

    sys.exit(1)


print(
    "\nImage Loaded Successfully!"
)


# ============================================================
# PREPARE IMAGE
# ============================================================

image_rgb = cv2.cvtColor(
    original_image,
    cv2.COLOR_BGR2RGB
)


image_rgb = cv2.resize(
    image_rgb,
    (IMG_SIZE, IMG_SIZE)
)


# ============================================================
# MOBILENETV2 PREPROCESSING
# ============================================================

image_array = image_rgb.astype(
    np.float32
)


image_input = preprocess_input(
    image_array
)


# ============================================================
# ADD BATCH DIMENSION
# ============================================================

image_input = np.expand_dims(
    image_input,
    axis=0
)


print(
    "Input Image Shape:",
    image_input.shape
)


# ============================================================
# PREDICTION
# ============================================================

prediction = model.predict(
    image_input,
    verbose=0
)


# ============================================================
# CHECK PREDICTION OUTPUT
# ============================================================

if prediction.shape[-1] != len(CLASS_NAMES):

    print(
        "\nERROR: Prediction output "
        "does not match class count."
    )

    sys.exit(1)


# ============================================================
# GET PREDICTED CLASS
# ============================================================

predicted_index = int(
    np.argmax(
        prediction[0]
    )
)


predicted_class = CLASS_NAMES[
    predicted_index
]


confidence = (
    float(
        prediction[0][predicted_index]
    ) * 100
)


# ============================================================
# DISPLAY PREDICTION
# ============================================================

print("\n==========================================")
print("              PREDICTION")
print("==========================================")


print(
    "Predicted Class :",
    predicted_class
)


print(
    "Confidence      :",
    f"{confidence:.2f}%"
)


# ============================================================
# CLASS PROBABILITIES
# ============================================================

print("\n==========================================")
print("          CLASS PROBABILITIES")
print("==========================================")


for index, class_name in enumerate(
    CLASS_NAMES
):

    probability = (
        float(
            prediction[0][index]
        ) * 100
    )

    print(
        f"{class_name:<12}: "
        f"{probability:6.2f}%"
    )


# ============================================================
# CREATE GRAD-CAM MODEL
# ============================================================

print("\n==========================================")
print("         CREATING GRAD-CAM MODEL")
print("==========================================")


# Create a model from the MobileNetV2 input
# to the target convolutional layer output.

gradcam_base_model = tf.keras.models.Model(

    inputs=base_model.input,

    outputs=last_conv_layer.output

)


# Create a second model from the convolutional
# feature map to the MobileNetV2 output.

gradcam_feature_model = tf.keras.models.Model(

    inputs=last_conv_layer.output,

    outputs=base_model.output

)


print(
    "Grad-CAM Base Model Created Successfully!"
)


# ============================================================
# CALCULATE GRADIENTS
# ============================================================

with tf.GradientTape() as tape:

    # Get convolutional feature maps

    conv_outputs = gradcam_base_model(
        image_input,
        training=False
    )


    tape.watch(
        conv_outputs
    )


    # Continue through the remainder of
    # MobileNetV2

    base_output = gradcam_feature_model(
        conv_outputs,
        training=False
    )


    # --------------------------------------------------------
    # PASS THROUGH OUTER CLASSIFIER
    # --------------------------------------------------------

    x = base_output


    # Global Average Pooling

    x = model.get_layer(
        "global_average_pooling"
    )(x)


    # Dense layer

    x = model.get_layer(
        "dense_128"
    )(x)


    # Dropout

    x = model.get_layer(
        "dropout"
    )(x)


    # Final prediction layer

    predictions = model.get_layer(
        "predictions"
    )(x)


    # Score for predicted class

    class_score = predictions[
        :,
        predicted_index
    ]


# ============================================================
# GET GRADIENTS
# ============================================================

grads = tape.gradient(
    class_score,
    conv_outputs
)


if grads is None:

    print(
        "\nERROR: Could not calculate "
        "Grad-CAM gradients."
    )

    sys.exit(1)


# ============================================================
# GLOBAL AVERAGE POOLING OF GRADIENTS
# ============================================================

pooled_grads = tf.reduce_mean(
    grads,
    axis=(1, 2)
)


# Remove batch dimension

conv_outputs = conv_outputs[0]

pooled_grads = pooled_grads[0]


# ============================================================
# CREATE GRAD-CAM HEATMAP
# ============================================================

heatmap = (

    conv_outputs
    @ pooled_grads[..., tf.newaxis]

)


heatmap = tf.squeeze(
    heatmap
)


# ============================================================
# APPLY RELU
# ============================================================

heatmap = tf.maximum(
    heatmap,
    0
)


# ============================================================
# NORMALIZE HEATMAP
# ============================================================

max_heatmap = tf.reduce_max(
    heatmap
)


if float(max_heatmap.numpy()) > 0:

    heatmap = heatmap / (
        max_heatmap + 1e-8
    )

else:

    print(
        "\nWARNING: Grad-CAM heatmap "
        "contains no positive activation."
    )


heatmap = heatmap.numpy()


# ============================================================
# HEATMAP INFORMATION
# ============================================================

print("\n==========================================")
print("        GRAD-CAM HEATMAP GENERATED")
print("==========================================")


print(
    "Heatmap Shape:",
    heatmap.shape
)


# ============================================================
# CREATE VISUALIZATION
# ============================================================

heatmap_uint8 = np.uint8(
    255 * heatmap
)


heatmap_resized = cv2.resize(
    heatmap_uint8,
    (IMG_SIZE, IMG_SIZE)
)


heatmap_color = cv2.applyColorMap(
    heatmap_resized,
    cv2.COLORMAP_JET
)


# ============================================================
# RESIZE ORIGINAL IMAGE
# ============================================================

original_resized = cv2.resize(
    original_image,
    (IMG_SIZE, IMG_SIZE)
)


# ============================================================
# OVERLAY HEATMAP
# ============================================================

overlay = cv2.addWeighted(
    original_resized,
    0.6,
    heatmap_color,
    0.4,
    0
)


# ============================================================
# ADD PREDICTION TEXT
# ============================================================

text = (
    f"{predicted_class} "
    f"({confidence:.2f}%)"
)


cv2.putText(

    overlay,

    text,

    (10, 30),

    cv2.FONT_HERSHEY_SIMPLEX,

    0.7,

    (255, 255, 255),

    2,

    cv2.LINE_AA

)


# ============================================================
# SAVE RESULT
# ============================================================

cv2.imwrite(
    OUTPUT_PATH,
    overlay
)


# ============================================================
# FINAL RESULT
# ============================================================

print("\n==========================================")
print("             FINAL RESULT")
print("==========================================")


print(
    "Predicted Class :",
    predicted_class
)


print(
    "Confidence      :",
    f"{confidence:.2f}%"
)


print(
    "Grad-CAM Result :",
    OUTPUT_PATH
)


# ============================================================
# MEDICAL DISCLAIMER
# ============================================================

print("\n==========================================")
print("             DISCLAIMER")
print("==========================================")

print(
    "This system is an educational/research "
    "prototype and is not a medical diagnostic tool."
)

print(
    "Predictions should not be used as a substitute "
    "for evaluation by a qualified medical professional."
)


print("\n==========================================")
print("       PREDICTION COMPLETED")
print("==========================================")