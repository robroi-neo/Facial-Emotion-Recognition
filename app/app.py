from flask import Flask, render_template, request, jsonify
from model_service import predict_emotion, preprocess_face, detect_face, is_callable
import base64
from io import BytesIO
from PIL import Image
import numpy as np
import cv2

app = Flask(__name__)

@app.route("/")
def index():
    return render_template('index.html')

@app.route("/camera")
def camera():
    return render_template("camera.html")

@app.route("/upload")
def upload():
    return render_template("file.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        image_data = request.form.get("image_data")
        if not image_data:
            return jsonify({"error": "No image data"}), 400

        header, encoded = image_data.split(",", 1)
        image_bytes = base64.b64decode(encoded)

        # processedCanvas sends the already-cropped 48x48 grayscale face image.
        # Convert it to BGR so preprocess_face() can handle it as normal.
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

        # preprocess_face handles: resize to 48x48, grayscale, normalize, reshape to (1,48,48,1)
        processed = preprocess_face(img_bgr)

        result = predict_emotion(processed)
        return jsonify(result)

    except Exception as e:
        print(f"[predict] Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/preprocess", methods=["POST"])
def preprocess():
    try:
        data = request.get_json()
        image_data = data.get("image_data")

        header, encoded = image_data.split(",", 1)
        image_bytes = base64.b64decode(encoded)
        image = Image.open(BytesIO(image_bytes))

        # Convert PIL → OpenCV BGR
        img_bgr = np.array(image)
        if img_bgr.shape[2] == 4:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGBA2BGR)
        else:
            img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_RGB2BGR)

        face_crop = detect_face(img_bgr)

        if face_crop is None:
            # Return blank 48x48 so processedCanvas shows something
            face_img = np.zeros((48, 48), dtype=np.uint8)
        else:
            # Resize + grayscale for display only (not normalized — that happens in /predict)
            face_img = cv2.resize(face_crop, (48, 48))
            face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

        display_image = Image.fromarray(face_img)
        buffered = BytesIO()
        display_image.save(buffered, format="PNG")
        processed_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        return jsonify({
            "processed_image": "data:image/png;base64," + processed_base64
        })

    except Exception as e:
        print(f"[preprocess] Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    pass