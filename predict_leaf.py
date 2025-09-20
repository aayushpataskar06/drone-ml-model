import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import sys

# Load model
model = tf.keras.models.load_model(
    r"C:\Users\manoj\OneDrive\Desktop\WEB DEV\plant-spray-sim\plant_disease_mobilenetv2.h5"
)

# Class labels (must match your dataset folders order!)
class_names = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy',
    'Potato___Early_blight', 'Potato___healthy',
    'Potato___Late_blight', 'Tomato_Bacterial_spot',
    'Tomato_Early_blight', 'Tomato_healthy',
    'Tomato_Late_blight', 'Tomato_Leaf_Mold',
    'Tomato_Septoria_leaf_spot', 'Tomato_Spider_mites_Two_spotted_spider_mite',
    'Tomato__Target_Spot', 'Tomato__Tomato_mosaic_virus',
    'Tomato__Tomato_YellowLeaf__Curl_Virus', 'background'
]

# Get image path from command line
img_path = sys.argv[1]

# Load and preprocess image
img = image.load_img(img_path, target_size=(128, 128))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0) / 255.0

# Predict
pred = model.predict(x)
predicted_class = np.argmax(pred, axis=1)[0]
confidence = np.max(pred)

print(f"✅ Prediction: {class_names[predicted_class]} ({confidence*100:.2f}%)")
