import os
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

OUTPUT_PATH = "gradcam_result.jpg"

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
print("          BRAIN TUMOR GRAD-CAM")
print("==========================================")


# ============================================================
# CHECK MODEL FILE
# ============================================================

print("\nLoading trained model...")

if not os.path.exists(MODEL_PATH):

    print("\nERROR: Model file not found!")
    print("Expected:", MODEL_PATH)
    raise SystemExit


# ============================================================
# LOAD MODEL
# ============================================================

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
# VALIDATE MODEL OUTPUT
# ============================================================

if model.output_shape[-1] != len(CLASS_NAMES):

    print("\nERROR: Model output does not match class count!")

    print(
        "Expected classes:",
        len(CLASS_NAMES)
    )

    print(
        "Model outputs:",
        model.output_shape[-1]
    )

    raise SystemExit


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

    raise SystemExit


print(
    "\nMobileNetV2 Base Model:",
    base_model.name
)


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

    print(
        "\nERROR: No convolutional layer found!"
    )

    raise SystemExit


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


IMAGE_PATH = input(
    "\nEnter MRI image path: "
).strip().strip('"')


# ============================================================
# CHECK IMAGE PATH
# ============================================================

if not os.path.exists(IMAGE_PATH):

    print("\nERROR: Image file not found!")

    print(
        "Path:",
        IMAGE_PATH
    )

    raise SystemExit


# ============================================================
# CHECK IMAGE EXTENSION
# ============================================================

if not IMAGE_PATH.lower().endswith(
    VALID_EXTENSIONS
):

    print("\nERROR: Unsupported image format!")

    print(
        "Supported formats:",
        ", ".join(VALID_EXTENSIONS)
    )

    raise SystemExit


# ============================================================
# LOAD IMAGE
# ============================================================

print("\n==========================================")
print("             LOADING IMAGE")
print("==========================================")


original_image = cv2.imread(
    IMAGE_PATH
)


if original_image is None:

    print(
        "\nERROR: Could not read image!"
    )

    raise SystemExit


print(
    "Original Image Loaded Successfully!"
)

print(
    "Original Image Shape:",
    original_image.shape
)


# ============================================================
# CONVERT BGR -> RGB
# ============================================================

image_rgb = cv2.cvtColor(
    original_image,
    cv2.COLOR_BGR2RGB
)


# ============================================================
# RESIZE IMAGE
# ============================================================

image_rgb = cv2.resize(
    image_rgb,
    (IMG_SIZE, IMG_SIZE)
)


# ============================================================
# MOBILE NET V2 PREPROCESSING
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
# NORMAL PREDICTION
# ============================================================

print("\n==========================================")
print("              PREDICTION")
print("==========================================")


prediction = model.predict(
    image_input,
    verbose=0
)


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
    prediction[0][predicted_index]
    * 100
)


# ============================================================
# DISPLAY PREDICTION
# ============================================================

print(
    "Predicted Class :",
    predicted_class
)

print(
    "Confidence      :",
    f"{confidence:.2f}%"
)


# ============================================================
# DISPLAY CLASS PROBABILITIES
# ============================================================

print("\n==========================================")
print("          CLASS PROBABILITIES")
print("==========================================")


for class_name, probability in zip(
    CLASS_NAMES,
    prediction[0]
):

    print(
        f"{class_name:<12}: "
        f"{probability * 100:6.2f}%"
    )


# ============================================================
# CREATE GRAD-CAM MODELS
# ============================================================

print("\n==========================================")
print("         CREATING GRAD-CAM MODEL")
print("==========================================")


# ------------------------------------------------------------
# Stage 1:
# MobileNetV2 input -> target convolutional layer
# ------------------------------------------------------------

gradcam_base_model = tf.keras.models.Model(
    inputs=base_model.input,
    outputs=last_conv_layer.output
)


# ------------------------------------------------------------
# Stage 2:
# Target convolutional layer -> MobileNetV2 output
# ------------------------------------------------------------

gradcam_feature_model = tf.keras.models.Model(
    inputs=last_conv_layer.output,
    outputs=base_model.output
)


print(
    "Grad-CAM Base Model Created Successfully!"
)

print(
    "Grad-CAM Feature Model Created Successfully!"
)


# ============================================================
# CALCULATE GRADIENTS
# ============================================================

print("\n==========================================")
print("        GENERATING GRAD-CAM")
print("==========================================")


with tf.GradientTape() as tape:

    # --------------------------------------------------------
    # Get convolutional feature maps
    # --------------------------------------------------------

    conv_outputs = gradcam_base_model(
        image_input,
        training=False
    )


    # --------------------------------------------------------
    # Make sure GradientTape watches feature maps
    # --------------------------------------------------------

    tape.watch(
        conv_outputs
    )


    # --------------------------------------------------------
    # Continue from target convolutional layer
    # to MobileNetV2 output
    # --------------------------------------------------------

    base_output = gradcam_feature_model(
        conv_outputs,
        training=False
    )


    # --------------------------------------------------------
    # Pass MobileNetV2 output through classifier
    # --------------------------------------------------------

    x = base_output


    x = model.get_layer(
        "global_average_pooling"
    )(x)


    x = model.get_layer(
        "dense_128"
    )(x)


    # --------------------------------------------------------
    # Dropout must be disabled during inference
    # --------------------------------------------------------

    x = model.get_layer(
        "dropout"
    )(
        x,
        training=False
    )


    predictions = model.get_layer(
        "predictions"
    )(x)


    # --------------------------------------------------------
    # Select predicted class score
    # --------------------------------------------------------

    class_score = predictions[
        :,
        predicted_index
    ]


# ============================================================
# CALCULATE GRADIENTS
# ============================================================

grads = tape.gradient(
    class_score,
    conv_outputs
)


if grads is None:

    print(
        "\nERROR: Gradients could not be calculated!"
    )

    raise SystemExit


# ============================================================
# GLOBAL AVERAGE POOLING
# ============================================================

pooled_grads = tf.reduce_mean(
    grads,
    axis=(1, 2)
)


# ============================================================
# REMOVE BATCH DIMENSION
# ============================================================

conv_outputs = conv_outputs[0]

pooled_grads = pooled_grads[0]


# ============================================================
# WEIGHT FEATURE MAPS
# ============================================================

heatmap = (
    conv_outputs
    @ pooled_grads[..., tf.newaxis]
)


# ============================================================
# REMOVE EXTRA DIMENSION
# ============================================================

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

heatmap_max = tf.reduce_max(
    heatmap
)


if float(heatmap_max) == 0:

    print(
        "\nWARNING: Grad-CAM heatmap is empty."
    )

    heatmap = tf.zeros_like(
        heatmap
    )

else:

    heatmap = heatmap / (
        heatmap_max + 1e-8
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
# CONVERT HEATMAP TO UINT8
# ============================================================

heatmap_uint8 = np.uint8(
    255 * heatmap
)


# ============================================================
# RESIZE HEATMAP
# ============================================================

heatmap_resized = cv2.resize(
    heatmap_uint8,
    (IMG_SIZE, IMG_SIZE)
)


# ============================================================
# APPLY COLOR MAP
# ============================================================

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
# CREATE OVERLAY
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
# SAVE GRAD-CAM RESULT
# ============================================================

save_success = cv2.imwrite(
    OUTPUT_PATH,
    overlay
)


if not save_success:

    print(
        "\nERROR: Could not save Grad-CAM image!"
    )

    raise SystemExit


# ============================================================
# FINAL RESULT
# ============================================================

print("\n==========================================")
print("       GRAD-CAM VISUALIZATION")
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
    "Saved Image     :",
    OUTPUT_PATH
)


# ============================================================
# DISCLAIMER
# ============================================================

print("\n==========================================")
print("             DISCLAIMER")
print("==========================================")


print(
    "This system is an educational/research prototype "
    "and is not a medical diagnostic tool."
)

print(
    "Grad-CAM is a visualization aid and should not be "
    "interpreted as definitive medical evidence."
)

print(
    "Predictions should not be used as a substitute for "
    "evaluation by a qualified medical professional."
)


# ============================================================
# COMPLETED
# ============================================================

print("\n==========================================")
print("       GRAD-CAM COMPLETED")
print("==========================================")