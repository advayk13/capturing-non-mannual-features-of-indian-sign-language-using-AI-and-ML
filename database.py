import sqlite3

DB_NAME = "isl_predictions.db"

def create_table():
    """Create a table to store video features & text predictions."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_features BLOB,  -- Stores extracted NMF features
            predicted_text TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def store_prediction(features, text):
    """Store extracted features and predicted text."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO predictions (video_features, predicted_text) VALUES (?, ?)", (features, text))
    conn.commit()
    conn.close()

def get_training_data():
    """Retrieve stored features & labels for retraining."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute("SELECT video_features, predicted_text FROM predictions")
    data = cursor.fetchall()
    conn.close()
    return data

# Create table on first run
create_table()
