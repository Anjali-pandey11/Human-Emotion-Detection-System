import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# =========================
# CONFIGURATION
# =========================

IMG_SIZE = 96
BATCH_SIZE = 32
EPOCHS = 20

# =========================
# DATA GENERATORS
# =========================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    width_shift_range=0.1,
    height_shift_range=0.1
)

train_ds = train_datagen.flow_from_directory(
    "small_dataset",
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True
)

val_ds = train_datagen.flow_from_directory(
    "small_dataset",
    target_size=(IMG_SIZE, IMG_SIZE),
    color_mode="rgb",
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)

# =========================
# CLASS NAMES
# =========================

print("\nClass Mapping:")
print(train_ds.class_indices)

# =========================
# MOBILENETV2 BASE MODEL
# =========================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

# =========================
# MODEL
# =========================

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dropout(0.3),
    Dense(128, activation="relu"),
    Dropout(0.3),
    Dense(6, activation="softmax")
])

# =========================
# COMPILE
# =========================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel Summary:")
model.summary()

# =========================
# CALLBACKS
# =========================

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    "mobilenet_emotion.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# =========================
# TRAINING
# =========================

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[
        early_stop,
        checkpoint
    ]
)

loss, accuracy = model.evaluate(val_ds)

print(f"\nValidation Accuracy: {accuracy*100:.2f}%")
print(f"Validation Loss: {loss:.4f}")

# =========================
# FINAL SAVE
# =========================

model.save("mobilenet_emotion_final.keras")

print("\nTraining Completed Successfully!")
print("Best Model Saved As: mobilenet_emotion.keras")
print("Final Model Saved As: mobilenet_emotion_final.keras")