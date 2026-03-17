
# Emojify v2: Facial Emotion Recognition Web App

## Overview
Emojify v2 is a web application that uses deep learning to recognize facial emotions from images or webcam video. It predicts emotions and displays corresponding emojis, providing an interactive and fun user experience.

## Features
- Real-time emotion detection via webcam or image upload
- Deep learning model (Custom VGG, TensorFlow/Keras)
- User-friendly web interface (Flask, HTML/CSS)
- Emoji overlay for detected emotions

## Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/emojify_v2.git
cd emojify_v2
```

### 2. Create and Activate Virtual Environment
```bash
python3 -m venv myEnv
source myEnv/bin/activate  # On Linux/Mac
myEnv\Scripts\activate    # On Windows
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Flask App
```bash
flask run --port 5500 --debug
```

## Usage
1. Open your browser and go to `http://localhost:5500`
2. Choose to capture video or upload an image
3. The app will predict the emotion and display the corresponding emoji

## Project Structure
```
app/
	app.py              # Main Flask app
	model_service.py    # Model loading and prediction
	static/             # CSS, images, JS
	templates/          # HTML templates
	uploads/            # Uploaded images
	model/              # Model files (not tracked by git)
	utils/              # Utility scripts
dataset/              # Training/testing data (not tracked by git)
models/               # Pretrained models (not tracked by git)
images/               # Emojis and sample images
```

## Website Flow
1. **Capture Video** → Redirect to video page
2. **Press Capture** → Image sent to model
3. **Model returns prediction** → Emoji displayed

## Notes
- Large model files and datasets are not tracked by git. See `.gitignore` for details.
- For best results, use a well-lit environment when capturing video.

---
Feel free to contribute or open issues for suggestions and improvements!