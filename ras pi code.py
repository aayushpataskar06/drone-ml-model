import cv2
import numpy as np
import tensorflow as tf
import RPi.GPIO as GPIO
import serial
import time

# ------------------------
# Setup GPIO
# ------------------------
RELAY_PIN = 18      # GPIO pin connected to relay
GPIO.setmode(GPIO.BCM)
GPIO.setup(RELAY_PIN, GPIO.OUT)
GPIO.output(RELAY_PIN, GPIO.LOW)  # Initially off

# ------------------------
# Setup Serial for Flight Controller
# ------------------------
# Example using UART serial; update with your flight controller baud rate
SERIAL_PORT = '/dev/ttyAMA0'
BAUD_RATE = 115200
ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)

# ------------------------
# Load CNN Model
# ------------------------
MODEL_PATH = 'plant_disease_model.h5'
model = tf.keras.models.load_model(MODEL_PATH)

# ------------------------
# Pi Camera Setup
# ------------------------
cap = cv2.VideoCapture(0)  # 0 for default camera
INPUT_SIZE = (224, 224)    # depends on your model input

def preprocess_image(frame):
    frame = cv2.resize(frame, INPUT_SIZE)
    frame = frame / 255.0  # normalize
    frame = np.expand_dims(frame, axis=0)
    return frame

def stop_drone():
    # Send stop command to flight controller
    # Example: sending 'STOP' string; update per your FC protocol
    ser.write(b'STOP\n')

def spray_on():
    GPIO.output(RELAY_PIN, GPIO.HIGH)

def spray_off():
    GPIO.output(RELAY_PIN, GPIO.LOW)

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Preprocess image
        img = preprocess_image(frame)

        # Predict
        prediction = model.predict(img)
        # Assuming binary classification: 0 = healthy, 1 = infected
        pred_class = np.argmax(prediction, axis=1)[0]

        if pred_class == 1:  # infected
            print("Infection detected! Stopping drone and spraying...")
            stop_drone()
            spray_on()
            time.sleep(2)  # spray duration
            spray_off()
        else:
            print("No infection detected.")

        time.sleep(0.5)  # loop delay

except KeyboardInterrupt:
    print("Exiting...")

finally:
    cap.release()
    GPIO.cleanup()
    ser.close()
