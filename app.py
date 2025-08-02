from flask import Flask, request, redirect, url_for, session, send_from_directory, render_template_string, jsonify
from flask_mysqldb import MySQL
import MySQLdb.cursors
from werkzeug.security import generate_password_hash, check_password_hash
import os
import cv2
import numpy as np
import tensorflow as tf
from nmf_detector import extract_nmf_features  
from database import store_prediction, get_training_data  

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# MySQL config
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = 'Ankit@2004'
app.config['MYSQL_DB'] = 'isl_db'

mysql = MySQL(app)


MODEL_PATH = "nmf_model.h5"
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    model = None  
    

def load_html(file_name):
    with open(file_name, 'r', encoding='utf-8') as file:
        return file.read()


@app.route('/<filename>.css')
def css(filename):
    return send_from_directory('.', filename + '.css')


@app.route('/')
def home():
    html = load_html('home.html')
    login_url = url_for('login')
    html = html.replace('{{ url_for(\'login\') }}', login_url)
    return render_template_string(html)


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    msg = ''
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
        cursor.execute('SELECT * FROM users WHERE username = %s', (username,))
        account = cursor.fetchone()

        if account:
            msg = 'Account already exists! Try logging in.'
        elif not username or not password:
            msg = 'Please fill out the form!'
        else:
            hashed_password = generate_password_hash(password)
            cursor.execute('INSERT INTO users (username, password) VALUES (%s, %s)', (username, hashed_password,))
            mysql.connection.commit()
            return redirect(url_for('login'))

    return render_template_string(load_html('signup.html'), msg=msg)


@app.route('/login', methods=['GET', 'POST'])
def login():
    msg = ''
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        cursor = mysql.connection.cursor(MySQLdb.cursors.DictCursor)
        cursor.execute('SELECT * FROM users WHERE username = %s', (username,))
        user = cursor.fetchone()

        if user and check_password_hash(user['password'], password):
            session['loggedin'] = True
            session['username'] = user['username']
            return redirect(url_for('predict'))
        else:
            msg = 'Incorrect username or password!'

    return render_template_string(load_html('login.html'), msg=msg)


@app.route('/predict')
def predict():
    if 'loggedin' in session:
        return render_template_string(load_html('predict.html'), username=session['username'])
    else:
        return redirect(url_for('login'))

@app.route('/upload_video', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'error': 'No video uploaded'})

    video_file = request.files['video']
    video_path = "uploaded_video.mp4"
    video_file.save(video_path)

   
    nmf_features = extract_nmf_features(video_path)
    
    if nmf_features is None:
        return jsonify({'error': 'Could not extract NMF features'})

    
    if model is None:
        return jsonify({'error': 'Prediction model is not available'})

    
    prediction = model.predict(np.array([nmf_features]))
    generated_text = interpret_prediction(prediction)  

    
    store_prediction(str(nmf_features.tolist()), generated_text)

    return jsonify({'generated_text': generated_text})


def interpret_prediction(prediction):
    sentences = [
        "The person is greeting with a hello.",
        "The person is asking for help.",
        "The person is expressing sadness.",
        "The person is excited.",
        "The person is describing an action.",
        "The person is giving instructions.",
        "The person is questioning something.",
        "The person is making a statement."
    ]
    return sentences[np.argmax(prediction)]


@app.route('/retrain', methods=['GET'])
def retrain():
    if 'loggedin' not in session:
        return redirect(url_for('login'))

    data = get_training_data()
    if not data:
        return jsonify({'message': 'Not enough data for training'})

    return jsonify({'message': 'Model retraining is currently disabled'})


@app.route('/logout')
def logout():
    session.pop('loggedin', None)
    session.pop('username', None)
    return redirect(url_for('home'))

if __name__ == '__main__':
    app.run(debug=True)
