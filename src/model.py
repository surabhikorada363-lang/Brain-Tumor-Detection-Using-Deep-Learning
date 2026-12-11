import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model

from tensorflow.keras.layers import (
    Input,
    RandomFlip,
    RandomRotation,
    RandomZoom,
    GlobalAveragePooling2D,
    Dense,
    Dropout
)


# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = 224
NUM_CLASSES = 4

FROZEN_LAYERS = 120

LEARNING_RATE = 1e-5

DROPOUT_RATE = 0.4

DENSE_UNITS = 128


# ============================================================
# LOAD PRETRAINED MOBILENETV2
# ============================================================

print("\n==========================================")
print("       LOADING MOBILENETV2")
print("==========================================")

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)


# ============================================================
# FINE-TUNING CONFIGURATION
# ============================================================

base_model.trainable = True


# Freeze the first 120 layers
for layer in base_model.layers[:FROZEN_LAYERS]:
    layer.trainable = False


# ============================================================
# INPUT
# ============================================================

inputs = Input(
    shape=(IMG_SIZE, IMG_SIZE, 3),
    name="input_image"
)


# ============================================================
# DATA AUGMENTATION
# ============================================================

x = RandomFlip(
    mode="horizontal",
    name="random_flip"
)(inputs)

x = RandomRotation(
    factor=0.05,
    name="random_rotation"
)(x)

x = RandomZoom(
    height_factor=0.05,
    width_factor=0.05,
    name="random_zoom"
)(x)


# ============================================================
# MOBILENETV2
# ============================================================

# training=False keeps Batch Normalization layers in
# inference mode during fine-tuning.

x = base_model(
    x,
    training=False
)


# ============================================================
# GLOBAL AVERAGE POOLING
# ============================================================

x = GlobalAveragePooling2D(
    name="global_average_pooling"
)(x)


# ============================================================
# DENSE LAYER
# ============================================================

x = Dense(
    DENSE_UNITS,
    activation="relu",
    name="dense_128"
)(x)


# ============================================================
# DROPOUT
# ============================================================

x = Dropout(
    DROPOUT_RATE,
    name="dropout"
)(x)


# ============================================================
# OUTPUT
# ============================================================

outputs = Dense(
    NUM_CLASSES,
    activation="softmax",
    name="predictions"
)(x)


# ============================================================
# CREATE MODEL
# ============================================================

model = Model(
    inputs=inputs,
    outputs=outputs,
    name="Brain_Tumor_MobileNetV2"
)


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),

    loss="categorical_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.TopKCategoricalAccuracy(
            k=2,
            name="top_2_accuracy"
        )
    ]
)


# ============================================================
# MODEL VALIDATION
# ============================================================

if NUM_CLASSES != 4:

    raise ValueError(
        "NUM_CLASSES must be 4 for this brain tumor "
        "classification project."
    )


if FROZEN_LAYERS >= len(base_model.layers):

    raise ValueError(
        "FROZEN_LAYERS must be smaller than the total "
        "number of MobileNetV2 layers."
    )


# ============================================================
# MODEL SUMMARY
# ============================================================

if __name__ == "__main__":

    print("\n==========================================")
    print("      MOBILENETV2 FINE-TUNING MODEL")
    print("==========================================")

    model.summary()


    # ========================================================
    # PARAMETER INFORMATION
    # ========================================================

    trainable_parameters = sum(
        tf.keras.backend.count_params(weight)
        for weight in model.trainable_weights
    )

    non_trainable_parameters = sum(
        tf.keras.backend.count_params(weight)
        for weight in model.non_trainable_weights
    )

    total_parameters = (
        trainable_parameters
        + non_trainable_parameters
    )


    # ========================================================
    # MODEL INFORMATION
    # ========================================================

    print("\n==========================================")
    print("          MODEL INFORMATION")
    print("==========================================")

    print(
        "Model Architecture       : MobileNetV2"
    )

    print(
        "Transfer Learning        : ImageNet"
    )

    print(
        "Input Size               : "
        f"{IMG_SIZE} x {IMG_SIZE} x 3"
    )

    print(
        "Number of Classes        : "
        f"{NUM_CLASSES}"
    )

    print(
        "Dense Units              : "
        f"{DENSE_UNITS}"
    )

    print(
        "Dropout Rate             : "
        f"{DROPOUT_RATE}"
    )

    print(
        "Learning Rate            : "
        f"{LEARNING_RATE}"
    )

    print(
        "Frozen MobileNetV2 Layers: "
        f"{FROZEN_LAYERS}"
    )

    print(
        "Total MobileNetV2 Layers : "
        f"{len(base_model.layers)}"
    )


    # ========================================================
    # PARAMETER INFORMATION
    # ========================================================

    print("\n==========================================")
    print("         PARAMETER INFORMATION")
    print("==========================================")

    print(
        "Trainable Parameters     : "
        f"{trainable_parameters:,}"
    )

    print(
        "Non-trainable Parameters : "
        f"{non_trainable_parameters:,}"
    )

    print(
        "Total Parameters         : "
        f"{total_parameters:,}"
    )


    # ========================================================
    # TRAINING METRICS
    # ========================================================

    print("\n==========================================")
    print("          TRAINING METRICS")
    print("==========================================")

    print(
        "Primary Metric           : Accuracy"
    )

    print(
        "Additional Metric        : Top-2 Accuracy"
    )

    print(
        "Loss Function            : "
        "Categorical Crossentropy"
    )

    print(
        "Optimizer                : Adam"
    )


    # ========================================================
    # MODEL CREATED
    # ========================================================

    print("\n==========================================")
    print("      MODEL CREATED SUCCESSFULLY")
    print("==========================================")