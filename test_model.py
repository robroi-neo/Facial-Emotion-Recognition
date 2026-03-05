import tensorflow as tf

print(f"TensorFlow version: {tf.__version__}")

# Attempt to load the model
try:
    model = tf.keras.models.load_model("models/model.keras")
    print("Model loaded successfully!")
    
    # Print model summary to confirm architecture loaded correctly
    model.summary()

except Exception as e:
    print(f"Failed to load model: {e}")