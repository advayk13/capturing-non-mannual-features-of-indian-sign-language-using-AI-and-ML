import tensorflow as tf
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from database import get_training_data

def train_model():
    """Retrain the ML model using stored data."""
    data = get_training_data()
    if not data:
        print("")
        return
    
    X_train, y_train = [], []
    for features, label in data:
        X_train.append(np.array(eval(features)))  
        y_train.append(label)
    
    X_train = np.array(X_train)
    y_train = np.array(y_train)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], X_train.shape[2])),
        LSTM(64),
        Dense(len(set(y_train)), activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=5, batch_size=8)

    model.save("nmf_model.h5") 
    print("Model retrained and updated.")

if __name__ == "__main__":
    train_model()
