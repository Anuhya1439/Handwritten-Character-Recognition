from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
import os

app = Flask(__name__)
model = tf.keras.models.load_model("../models/handwritten_cnn.h5")
class_names = os.listdir("../data")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        file = request.files["file"]
        if file:
            img = Image.open(file).resize((32, 32))
            img_array = np.array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            preds = model.predict(img_array)
            prediction = class_names[np.argmax(preds)]
    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
