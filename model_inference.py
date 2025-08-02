import tensorflow as tf
import numpy as np
from nmf_detector import extract_nmf_features

MODEL_PATH = "nmf_model.h5"

def load_model():
    """Load the pre-trained model."""
    return tf.keras.models.load_model(MODEL_PATH)

def predict_text(video_path):
    """Use the model to predict text from video features."""
    model = load_model()
    features = extract_nmf_features(video_path)
    features = np.expand_dims(features, axis=0)  

    prediction = model.predict(features)
    predicted_text = decode_prediction(prediction)
    return predicted_text

    return sentences[np.argmax(prediction)]
