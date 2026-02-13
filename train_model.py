import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
import os

TRAIN_DIR = "training/dataset/train"
VAL_DIR = "training/dataset/val"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15

train_datagen = ImageDataGenerator(
    rescale=1/255.,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)

val_datagen = ImageDataGenerator(rescale=1/255.)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

print("==== CLASS INDICES ====")
print(train_generator.class_indices)
print("=======================")


# -----------------------------
#   1. BUILD MODEL (FROZEN)
# -----------------------------
base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
output = Dense(len(train_generator.class_indices), activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)
model.compile(optimizer=Adam(1e-3), loss='categorical_crossentropy', metrics=['accuracy'])

print("\n=== Training classifier head (frozen EfficientNet)… ===")
model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=EPOCHS
)

model.save("training/model/model_efficientnet_initial.h5")
print("Initial training complete!")


# -------------------------------------------------------
#   2. UNFREEZE EFFICIENTNET FOR FINE-TUNING
# -------------------------------------------------------
print("\n=== Unfreezing EfficientNet for fine-tuning… ===")
base_model.trainable = True  # <--- THE MOST IMPORTANT LINE


# Re-compile with lower LR
model.compile(
    optimizer=Adam(1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n=== Fine-tuning started… ===")
history_finetune = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10
)

model.save("training/model/model_efficientnet_finetuned.h5")
print("\nFine-tuning complete! FINAL MODEL SAVED.")
