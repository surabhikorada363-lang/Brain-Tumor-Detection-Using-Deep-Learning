import tensorflow as tf
import numpy as np

from preprocess import get_data
from model import model


# ============================================================
# CONFIGURATION
# ============================================================

EPOCHS = 20

MODEL_PATH = "brain_tumor_model_class_weighted.keras"

CLASS_NAMES = [
    "Glioma",
    "Meningioma",
    "No Tumor",
    "Pituitary"
]


# ============================================================
# LOAD DATASET
# ============================================================

print("\n==========================================")
print("    LOADING DATA FOR CLASS-WEIGHTED TRAINING")
print("==========================================")

train_dataset, validation_dataset = get_data()


# ============================================================
# CALCULATE CLASS DISTRIBUTION
# ============================================================

print("\n==========================================")
print("         TRAINING CLASS DISTRIBUTION")
print("==========================================")

class_counts = np.zeros(len(CLASS_NAMES), dtype=np.int64)

for _, labels in train_dataset:
    label_indices = np.argmax(labels.numpy(), axis=1)

    for class_index in label_indices:
        class_counts[class_index] += 1


total_images = np.sum(class_counts)
num_classes = len(CLASS_NAMES)


print("\nClass distribution:")

for index, name in enumerate(CLASS_NAMES):

    percentage = (
        class_counts[index] / total_images
    ) * 100

    print(
        f"{index} -> {name:<12} : "
        f"{class_counts[index]:4d} images "
        f"({percentage:.2f}%)"
    )


# ============================================================
# CALCULATE BALANCED CLASS WEIGHTS
# ============================================================

class_weights = {}

for class_index in range(num_classes):

    class_weights[class_index] = (
        total_images /
        (num_classes * class_counts[class_index])
    )


print("\n==========================================")
print("            CLASS WEIGHTS")
print("==========================================")

for index, name in enumerate(CLASS_NAMES):

    print(
        f"{index} -> {name:<12} : "
        f"{class_weights[index]:.4f}"
    )


# ============================================================
# CALLBACKS
# ============================================================

early_stopping = tf.keras.callbacks.EarlyStopping(

    monitor="val_loss",

    patience=4,

    restore_best_weights=True,

    mode="min",

    verbose=1
)


reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.5,

    patience=2,

    min_lr=1e-7,

    mode="min",

    verbose=1
)


checkpoint = tf.keras.callbacks.ModelCheckpoint(

    MODEL_PATH,

    monitor="val_loss",

    save_best_only=True,

    mode="min",

    verbose=1
)


# ============================================================
# START TRAINING
# ============================================================

print("\n==========================================")
print("     STARTING CLASS-WEIGHTED FINE-TUNING")
print("==========================================")

history = model.fit(

    train_dataset,

    validation_data=validation_dataset,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=[
        early_stopping,
        reduce_lr,
        checkpoint
    ],

    verbose=1
)


# ============================================================
# TRAINING COMPLETED
# ============================================================

print("\n==========================================")
print("       CLASS-WEIGHTED TRAINING DONE")
print("==========================================")

print("\nBest model saved as:")
print(MODEL_PATH)


# ============================================================
# BEST VALIDATION RESULTS
# ============================================================

best_epoch_index = np.argmin(
    history.history["val_loss"]
)

best_epoch = best_epoch_index + 1

best_val_loss = history.history["val_loss"][
    best_epoch_index
]

best_val_accuracy = history.history["val_accuracy"][
    best_epoch_index
]


# ============================================================
# DISPLAY BEST RESULTS
# ============================================================

print("\n==========================================")
print("          BEST MODEL RESULTS")
print("==========================================")

print(
    f"Best Epoch           : {best_epoch}"
)

print(
    f"Best Validation Loss : "
    f"{best_val_loss:.4f}"
)

print(
    f"Validation Accuracy  : "
    f"{best_val_accuracy * 100:.2f}%"
)


# ============================================================
# FINAL TRAINING SUMMARY
# ============================================================

final_epoch = len(
    history.history["loss"]
)

print("\n==========================================")
print("          TRAINING SUMMARY")
print("==========================================")

print(
    f"Total Epochs Run     : {final_epoch}"
)

print(
    f"Best Epoch           : {best_epoch}"
)

print(
    f"Best Validation Acc. : "
    f"{best_val_accuracy * 100:.2f}%"
)

print(
    f"Best Validation Loss : "
    f"{best_val_loss:.4f}"
)

print(
    f"Model File           : {MODEL_PATH}"
)


print("\n==========================================")
print("       TRAINING COMPLETED SUCCESSFULLY")
print("==========================================")