import os
import sys
import cv2
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "brain_tumor_model_class_weighted.keras"

TEST_FOLDER = "Dataset/Testing"

IMG_SIZE = 224

CLASS_NAMES = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]

CLASS_MAPPING = {
    "glioma": 0,
    "meningioma": 1,
    "notumor": 2,
    "pituitary": 3
}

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
print("       BRAIN TUMOR MODEL EVALUATION")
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

print("\nModel Input Shape :", model.input_shape)
print("Model Output Shape:", model.output_shape)


# ============================================================
# CHECK MODEL OUTPUT
# ============================================================

if model.output_shape[-1] != len(CLASS_NAMES):

    print("\nERROR: Model output classes do not match CLASS_NAMES!")

    print(
        "Model outputs:",
        model.output_shape[-1]
    )

    print(
        "Expected:",
        len(CLASS_NAMES)
    )

    sys.exit(1)


# ============================================================
# CHECK TESTING FOLDER
# ============================================================

if not os.path.exists(TEST_FOLDER):

    print("\nERROR: Testing folder not found!")
    print("Expected:", TEST_FOLDER)

    sys.exit(1)


# ============================================================
# CLASS INFORMATION
# ============================================================

print("\n==========================================")
print("           CLASS INFORMATION")
print("==========================================")

print("\nClass order:")

for index, class_name in enumerate(CLASS_NAMES):

    print(
        f"{index} -> {class_name}"
    )


# ============================================================
# STORE ACTUAL AND PREDICTED LABELS
# ============================================================

y_true = []
y_pred = []


# ============================================================
# CLASS IMAGE COUNTS
# ============================================================

class_counts = {
    class_name: 0
    for class_name in CLASS_NAMES
}


# ============================================================
# INVALID IMAGE COUNT
# ============================================================

invalid_images = 0


# ============================================================
# LOAD TESTING DATA
# ============================================================

print("\n==========================================")
print("        LOADING TESTING DATA")
print("==========================================")


for folder in sorted(os.listdir(TEST_FOLDER)):

    folder_path = os.path.join(
        TEST_FOLDER,
        folder
    )


    # --------------------------------------------------------
    # Skip files
    # --------------------------------------------------------

    if not os.path.isdir(folder_path):
        continue


    # --------------------------------------------------------
    # Get class name
    # --------------------------------------------------------

    folder_name = folder.lower()


    # --------------------------------------------------------
    # Check valid class
    # --------------------------------------------------------

    if folder_name not in CLASS_MAPPING:

        print(
            f"\nSkipping unknown folder: {folder}"
        )

        continue


    # --------------------------------------------------------
    # Actual class index
    # --------------------------------------------------------

    actual_index = CLASS_MAPPING[
        folder_name
    ]


    class_display_name = CLASS_NAMES[
        actual_index
    ]


    print(
        f"\nReading {folder}: "
        f"class index = {actual_index}"
    )


    # --------------------------------------------------------
    # Get image files
    # --------------------------------------------------------

    image_files = [

        image_name

        for image_name in os.listdir(folder_path)

        if image_name.lower().endswith(
            VALID_EXTENSIONS
        )
    ]


    print(
        f"Images found: {len(image_files)}"
    )


    # ========================================================
    # READ IMAGES
    # ========================================================

    for image_name in sorted(image_files):

        image_path = os.path.join(
            folder_path,
            image_name
        )


        # ----------------------------------------------------
        # Read image
        # ----------------------------------------------------

        image = cv2.imread(
            image_path
        )


        # ----------------------------------------------------
        # Check invalid image
        # ----------------------------------------------------

        if image is None:

            invalid_images += 1

            print(
                f"Warning: Could not read {image_name}"
            )

            continue


        # ----------------------------------------------------
        # Convert BGR -> RGB
        # ----------------------------------------------------

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )


        # ----------------------------------------------------
        # Resize image
        # ----------------------------------------------------

        image = cv2.resize(
            image,
            (IMG_SIZE, IMG_SIZE)
        )


        # ----------------------------------------------------
        # Convert to float32
        # ----------------------------------------------------

        image = image.astype(
            np.float32
        )


        # ----------------------------------------------------
        # MobileNetV2 preprocessing
        # ----------------------------------------------------

        image = preprocess_input(
            image
        )


        # ----------------------------------------------------
        # Add batch dimension
        # ----------------------------------------------------

        image = np.expand_dims(
            image,
            axis=0
        )


        # ====================================================
        # MODEL PREDICTION
        # ====================================================

        prediction = model.predict(
            image,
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


        # ----------------------------------------------------
        # Store labels
        # ----------------------------------------------------

        y_true.append(
            actual_index
        )

        y_pred.append(
            predicted_index
        )


        class_counts[
            class_display_name
        ] += 1


# ============================================================
# CHECK DATA
# ============================================================

if len(y_true) == 0:

    print("\nERROR: No test images were found!")

    sys.exit(1)


# ============================================================
# CONVERT TO NUMPY ARRAYS
# ============================================================

y_true_array = np.array(
    y_true
)

y_pred_array = np.array(
    y_pred
)


# ============================================================
# CALCULATE METRICS
# ============================================================

accuracy = accuracy_score(
    y_true_array,
    y_pred_array
)


macro_f1 = f1_score(
    y_true_array,
    y_pred_array,
    labels=[0, 1, 2, 3],
    average="macro",
    zero_division=0
)


weighted_f1 = f1_score(
    y_true_array,
    y_pred_array,
    labels=[0, 1, 2, 3],
    average="weighted",
    zero_division=0
)


# ============================================================
# CORRECT / WRONG PREDICTIONS
# ============================================================

correct_predictions = np.sum(
    y_true_array == y_pred_array
)


wrong_predictions = np.sum(
    y_true_array != y_pred_array
)


total_images = len(
    y_true_array
)


# ============================================================
# FINAL TEST RESULTS
# ============================================================

print("\n==========================================")
print("           FINAL TEST RESULTS")
print("==========================================")

print(
    f"Total Test Images   : "
    f"{total_images}"
)

print(
    f"Correct Predictions : "
    f"{correct_predictions}"
)

print(
    f"Wrong Predictions   : "
    f"{wrong_predictions}"
)

print(
    f"Invalid Images      : "
    f"{invalid_images}"
)

print(
    f"Test Accuracy       : "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Macro F1 Score      : "
    f"{macro_f1 * 100:.2f}%"
)

print(
    f"Weighted F1 Score   : "
    f"{weighted_f1 * 100:.2f}%"
)


# ============================================================
# TEST DATA CLASS DISTRIBUTION
# ============================================================

print("\n==========================================")
print("       TEST DATA CLASS DISTRIBUTION")
print("==========================================")

for class_name in CLASS_NAMES:

    print(
        f"{class_name:<12}: "
        f"{class_counts[class_name]} images"
    )


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n==========================================")
print("        CLASSIFICATION REPORT")
print("==========================================")

report = classification_report(

    y_true_array,

    y_pred_array,

    labels=[
        0,
        1,
        2,
        3
    ],

    target_names=CLASS_NAMES,

    digits=4,

    zero_division=0
)

print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_true_array,

    y_pred_array,

    labels=[
        0,
        1,
        2,
        3
    ]
)


print("\n==========================================")
print("           CONFUSION MATRIX")
print("==========================================")

print(cm)


# ============================================================
# EASY-TO-READ CONFUSION MATRIX
# ============================================================

print("\n==========================================")
print("       CONFUSION MATRIX DETAILS")
print("==========================================")

print(
    "\nRows    = Actual Class"
)

print(
    "Columns = Predicted Class\n"
)


print(
    f"{'Actual':<15}"
    f"{'Glioma':>10}"
    f"{'Meningioma':>13}"
    f"{'No Tumor':>11}"
    f"{'Pituitary':>12}"
)


for i, class_name in enumerate(
    CLASS_NAMES
):

    print(

        f"{class_name:<15}"

        f"{cm[i][0]:>10}"

        f"{cm[i][1]:>13}"

        f"{cm[i][2]:>11}"

        f"{cm[i][3]:>12}"

    )


# ============================================================
# PER-CLASS RECALL
# ============================================================

print("\n==========================================")
print("          PER-CLASS RECALL")
print("==========================================")


for i, class_name in enumerate(
    CLASS_NAMES
):

    actual_count = np.sum(
        y_true_array == i
    )

    correct_count = cm[i][i]


    if actual_count > 0:

        recall = (
            correct_count /
            actual_count
        ) * 100

    else:

        recall = 0


    print(

        f"{class_name:<12}: "
        f"{recall:.2f}%"

    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n==========================================")
print("             FINAL SUMMARY")
print("==========================================")

print(
    "Model       : MobileNetV2 + Class Weighting"
)

print(
    f"Test Images : {total_images}"
)

print(
    f"Accuracy    : {accuracy * 100:.2f}%"
)

print(
    f"Macro F1    : {macro_f1 * 100:.2f}%"
)

print(
    f"Weighted F1 : {weighted_f1 * 100:.2f}%"
)


print("\n==========================================")
print("       EVALUATION COMPLETED")
print("==========================================")