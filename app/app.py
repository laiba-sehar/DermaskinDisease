from flask import Flask, render_template, request
import os
import uuid

from predict import predict_image
from gradcam import generate_gradcam

# NEW IMPORTS
from clip_utils import compute_clip_scores
from blip_caption import generate_caption
from explain_vlm import generate_explanation



from tensorflow.keras.models import load_model

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load your model once (not inside route)
model = load_model("../training/model/model_skin_disease.h5")


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]

        # Save the uploaded image
        filename = str(uuid.uuid4()) + ".jpg"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        file.save(filepath)

        # STEP 1: EfficientNet prediction
        predicted_class, confidence = predict_image(filepath)

        # STEP 2: Grad-CAM
        gradcam_path = generate_gradcam(model, filepath)

        # STEP 3: CLIP Re-check
        class_list = [
            "actinic_keratosis", "basal_cell_carcinoma", "benign_keratosis",
            "dermatofibroma", "melanocytic_nevus", "melanoma", "vascular_lesion"
        ]
        clip_scores = compute_clip_scores(filepath, class_list)

        # STEP 4: BLIP caption
        caption = generate_caption(filepath)

        # STEP 5: GPT explanation
        explanation = generate_explanation(predicted_class, confidence, caption, clip_scores)


        return render_template(
            "result.html",
            image_path=filepath,
            gradcam_path=gradcam_path,
            predicted_class=predicted_class,
            confidence=round(confidence * 100, 2),
            clip_scores=clip_scores,
            caption=caption,
            explanation=explanation
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
