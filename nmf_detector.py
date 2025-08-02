import cv2
import mediapipe as mp
import numpy as np

mp_holistic = mp.solutions.holistic

def extract_nmf_features(video_path):
    """Extract non-manual features (NMF) from the given video file."""
    cap = cv2.VideoCapture(video_path)
    holistic = mp_holistic.Holistic()
    features = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break  

        
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb_frame)

        
        if results.face_landmarks:
            features.append(np.array([[p.x, p.y, p.z] for p in results.face_landmarks.landmark]))

    cap.release()
    holistic.close()
    
    return np.array(features) 
