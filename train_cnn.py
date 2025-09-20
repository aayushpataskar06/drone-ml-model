# train_local.py
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, callbacks
import datetime

# ===== CONFIG =====
DATASET_DIR = r"C:\Users\manoj\OneDrive\Desktop\WEB DEV\plant-spray-sim\PlantVillage"
IMG_SIZE = 224         # MobileNetV2 standard input
BATCH_SIZE = 16        # reduce if you get memory issues
EPOCHS = 10            # increase if you have time/GPU
MODEL_OUT = r"C:\Users\manoj\OneDrive\Desktop\WEB DEV\plant-spray-sim\plant_disease_mobilenetv2.h5"
LOG_DIR = r"C:\Users\manoj\OneDrive\Desktop\WEB DEV\plant-spray-sim\tensorboard_logs"

# ===== GPU CHECK (optional) =====
print("TensorFlow version:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices('GPU'))

# ===== Data loaders with augmentation =====
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.05,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)

train_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

num_classes = train_gen.num_classes
print("Num classes:", num_classes)

# ===== Build model (transfer learning) =====
base = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights='imagenet')
base.trainable = False  # freeze base initially

model = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.25),
    layers.Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()

# ===== Callbacks =====
ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
tb_cb = callbacks.TensorBoard(log_dir=os.path.join(LOG_DIR, ts))
ckpt_cb = callbacks.ModelCheckpoint(MODEL_OUT, save_best_only=True, monitor='val_accuracy', mode='max')
es_cb = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
rlr_cb = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)

# ===== Train =====
history = model.fit(
    train_gen,
    epochs=EPOCHS,
    validation_data=val_gen,
    callbacks=[tb_cb, ckpt_cb, es_cb, rlr_cb]
)

# ===== Optional: unfreeze top layers and fine-tune =====
# Uncomment to fine-tune
# base.trainable = True
# for layer in base.layers[:-20]:
#     layer.trainable = False
# model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
# model.fit(train_gen, epochs=5, validation_data=val_gen, callbacks=[tb_cb, ckpt_cb, rlr_cb])

# ===== Save final model (already saved by checkpoint) =====
model.save(MODEL_OUT)
print("Saved model to:", MODEL_OUT)
