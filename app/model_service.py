from pathlib import Path
import numpy as np
from tensorflow.keras.models import load_model
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import cv2

# ======== BASE DIRECTORY =========
BASE_DIR = Path(__file__).resolve().parent.parent

# ======== Load Model =========
MODEL_PATH = BASE_DIR / "models" / "CustomVGG.keras"
model = load_model(MODEL_PATH)

# ======== MediaPipe Face Detector (New Tasks API) =========
# Download the .tflite model and place it in your models/ folder:
# https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite
FACE_DETECTOR_MODEL = BASE_DIR / "models" / "blaze_face_short_range.tflite"

base_options = mp_python.BaseOptions(model_asset_path=str(FACE_DETECTOR_MODEL))
options = mp_vision.FaceDetectorOptions(
    base_options=base_options,
    min_detection_confidence=0.4
)
face_detector = mp_vision.FaceDetector.create_from_options(options)

# ======== FER2013 CLASSES ===========
emotion_labels = [
    "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"
]

def preprocess_face(face_img):
    face_img = cv2.resize(face_img, (48, 48))
    face_img = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    face_img = face_img / 255.0
    face_img = np.reshape(face_img, (1, 48, 48, 1))
    return face_img

def detect_face(image, padding=0.15):
    h_img, w_img = image.shape[:2]

    # New API requires an mp.Image object in RGB format
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    results = face_detector.detect(mp_image)

    if not results.detections:
        return None

    # New API uses absolute pixel coords (not relative like the old API)
    bbox = results.detections[0].bounding_box
    x, y = bbox.origin_x, bbox.origin_y
    w, h = bbox.width, bbox.height

    pad_x = int(padding * w)
    pad_y = int(padding * h)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w_img, x + w + pad_x)
    y2 = min(h_img, y + h + pad_y)

    return image[y1:y2, x1:x2]  # raw BGR face crop

def predict_emotion(processed_img):
    preds = model.predict(processed_img, verbose=0)[0]
    probabilities = {
        emotion_labels[i]: float(preds[i])
        for i in range(len(emotion_labels))
    }
    top_class = emotion_labels[np.argmax(preds)]
    return {
        "top_emotion": top_class,
        "probabilities": probabilities
    }

def is_callable():
    return "true"

if __name__ == "__main__":
    print(BASE_DIR)
    print(MODEL_PATH.exists())
    print(MODEL_PATH.suffix)