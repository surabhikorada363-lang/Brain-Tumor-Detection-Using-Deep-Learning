import tensorflow as tf

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# ============================================================
# CONFIGURATION
# ============================================================

IMG_SIZE = 224
BATCH_SIZE = 32

TRAIN_DIR = "Dataset/Training"

SEED = 42

VALIDATION_SPLIT = 0.20


# ============================================================
# EXPECTED CLASS ORDER
# ============================================================

EXPECTED_CLASSES = [
    "glioma",
    "meningioma",
    "notumor",
    "pituitary"
]


# ============================================================
# IMAGE PREPROCESSING FUNCTION
# ============================================================

def preprocess_images(images, labels):

    images = tf.cast(
        images,
        tf.float32
    )

    images = preprocess_input(
        images
    )

    return (
        images,
        labels
    )


# ============================================================
# LOAD TRAINING DATASET
# ============================================================

print("\n==========================================")
print("       LOADING BRAIN TUMOR DATASET")
print("==========================================")

print("\nLoading training dataset...")

train_dataset = tf.keras.utils.image_dataset_from_directory(

    TRAIN_DIR,

    validation_split=VALIDATION_SPLIT,

    subset="training",

    seed=SEED,

    image_size=(
        IMG_SIZE,
        IMG_SIZE
    ),

    batch_size=BATCH_SIZE,

    label_mode="categorical",

    shuffle=True
)


# ============================================================
# LOAD VALIDATION DATASET
# ============================================================

print("\nLoading validation dataset...")

validation_dataset = tf.keras.utils.image_dataset_from_directory(

    TRAIN_DIR,

    validation_split=VALIDATION_SPLIT,

    subset="validation",

    seed=SEED,

    image_size=(
        IMG_SIZE,
        IMG_SIZE
    ),

    batch_size=BATCH_SIZE,

    label_mode="categorical",

    shuffle=False
)


# ============================================================
# CLASS INFORMATION
# ============================================================

class_names = train_dataset.class_names


print("\n==========================================")
print("             CLASS INFORMATION")
print("==========================================")

print(
    "Classes found:",
    class_names
)


# ============================================================
# VALIDATE NUMBER OF CLASSES
# ============================================================

if len(class_names) != 4:

    raise ValueError(
        "\nERROR: Expected exactly 4 classes, "
        f"but found {len(class_names)} classes:\n"
        f"{class_names}"
    )


# ============================================================
# VALIDATE CLASS NAMES
# ============================================================

if class_names != EXPECTED_CLASSES:

    raise ValueError(
        "\nERROR: Class order does not match "
        "the expected class order.\n\n"
        f"Expected: {EXPECTED_CLASSES}\n"
        f"Found   : {class_names}\n\n"
        "Please check the Dataset/Training folder names."
    )


# ============================================================
# DISPLAY CLASS MAPPING
# ============================================================

print("\nClass mapping:")

for index, class_name in enumerate(class_names):

    print(
        f"{index} -> {class_name}"
    )


# ============================================================
# MOBILE NET V2 PREPROCESSING
# ============================================================

print("\n==========================================")
print("          IMAGE PREPROCESSING")
print("==========================================")

print(
    "Preprocessing: MobileNetV2"
)

print(
    "Input pixel range: 0-255"
)

print(
    "Output pixel range: approximately -1 to 1"
)


# ============================================================
# PREPROCESS TRAINING DATA
# ============================================================

train_dataset = train_dataset.map(

    preprocess_images,

    num_parallel_calls=tf.data.AUTOTUNE
)


# ============================================================
# PREPROCESS VALIDATION DATA
# ============================================================

validation_dataset = validation_dataset.map(

    preprocess_images,

    num_parallel_calls=tf.data.AUTOTUNE
)


# ============================================================
# PREFETCH
# ============================================================

train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)

validation_dataset = validation_dataset.prefetch(
    tf.data.AUTOTUNE
)


# ============================================================
# DATASET CARDINALITY
# ============================================================

training_batches = (
    tf.data.experimental.cardinality(
        train_dataset
    ).numpy()
)

validation_batches = (
    tf.data.experimental.cardinality(
        validation_dataset
    ).numpy()
)


# ============================================================
# DATASET INFORMATION
# ============================================================

print("\n==========================================")
print("          DATASET INFORMATION")
print("==========================================")

print(
    "Training Directory   :",
    TRAIN_DIR
)

print(
    "Image Size           :",
    f"{IMG_SIZE} x {IMG_SIZE}"
)

print(
    "Batch Size           :",
    BATCH_SIZE
)

print(
    "Validation Split     :",
    f"{VALIDATION_SPLIT * 100:.0f}%"
)

print(
    "Training Batches     :",
    training_batches
)

print(
    "Validation Batches   :",
    validation_batches
)


# ============================================================
# APPROXIMATE IMAGE COUNTS
# ============================================================

training_images = (
    training_batches * BATCH_SIZE
)

validation_images = (
    validation_batches * BATCH_SIZE
)


print(
    "Approx. Training Images   :",
    training_images
)

print(
    "Approx. Validation Images :",
    validation_images
)


# ============================================================
# FUNCTION TO RETURN DATA
# ============================================================

def get_data():

    return (
        train_dataset,
        validation_dataset
    )


# ============================================================
# COMPLETED
# ============================================================

print("\n==========================================")
print("       DATASET LOADED SUCCESSFULLY")
print("==========================================")