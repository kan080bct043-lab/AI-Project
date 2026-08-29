from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
import os

app = Flask(__name__)

# Upload configuration
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# Load trained model
model = load_model("Flower_Recog_Model.keras")


# Flower classes
flower_names = [
    "Daisy",
    "Dandelion",
    "Rose",
    "Sunflower",
    "Tulip"
]


# Classify image
def classify_image(image_path):

    input_image = tf.keras.utils.load_img(
        image_path,
        target_size=(180, 180)
    )

    input_image_array = tf.keras.utils.img_to_array(
        input_image
    )

    input_image_exp_dim = tf.expand_dims(
        input_image_array,
        0
    )

    predictions = model.predict(
        input_image_exp_dim,
        verbose=0
    )

    result = tf.nn.softmax(predictions[0])

    flower = flower_names[np.argmax(result)]

    confidence = float(
        np.max(result) * 100
    )

    return flower, confidence


# ---------------- HOME PAGE ----------------

@app.route("/")
def home():

    return render_template("home.html")


# ---------------- UPLOAD PAGE ----------------

@app.route("/upload", methods=["GET", "POST"])
def upload():

    flower = None
    confidence = None
    image_path = None
    error = None

    if request.method == "POST":

        # Check whether image was uploaded
        if "image" not in request.files:

            error = "Please select an image."

            return render_template(
                "upload.html",
                error=error
            )

        file = request.files["image"]

        # Check filename
        if file.filename == "":

            error = "Please select an image."

            return render_template(
                "upload.html",
                error=error
            )

        # Save uploaded image
        filename = file.filename

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        file.save(filepath)

        # Classify image
        flower, confidence = classify_image(
            filepath
        )

        # Path used by HTML
        image_path = "/" + filepath.replace("\\", "/")

    return render_template(
        "upload.html",
        flower=flower,
        confidence=confidence,
        image_path=image_path,
        error=error
    )


# Run Flask application
if __name__ == "__main__":
    app.run(
        debug=True
    )