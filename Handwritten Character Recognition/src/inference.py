import tensorflow as tf
import numpy as np
from PIL import Image
import os

def predict_image(image_path, model_path="models/handwritten_cnn.h5", data_dir="../data"):
    model = tf.keras.models.load_model(model_path)
    class_names = os.listdir(data_dir)

    img = Image.open(image_path).resize((32, 32))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = model.predict(img_array)
    predicted_class = class_names[np.argmax(preds)]
    confidence = np.max(preds)

    return predicted_class, confidence

if __name__ == "__main__":
    char, conf = predict_image("test.png")
    print(f"Prediction: {char} ({conf*100:.2f}%)")
