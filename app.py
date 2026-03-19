from flask import Flask, render_template, request
import numpy as np
import cv2
from keras.models import load_model
import webbrowser
import logging
import time
import base64
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 1
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

class UserSession(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    language = db.Column(db.String(50))
    singer = db.Column(db.String(100))
    emotion = db.Column(db.String(50))
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

with app.app_context():
    db.create_all()

# Setup logging
logging.basicConfig(level=logging.INFO)

# Global info dictionary
info = {}

# Load model and cascade
haarcascade = "haarcascade_frontalface_default.xml"
label_map = ['ANGER', 'NEUTRAL', 'FEAR', 'HAPPY', 'SAD', 'SURPRISE']
logging.info("Loading emotion detection model...")
model = load_model('model.h5')
cascade = cv2.CascadeClassifier(haarcascade)

# Emotion-to-genre mapping (optional enhancement)
emotion_genre_map = {
    'HAPPY': 'pop',
    'SAD': 'acoustic',
    'ANGER': 'rock',
    'FEAR': 'ambient',
    'SURPRISE': 'electronic',
    'NEUTRAL': 'chill'
}

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/choose_singer', methods=["POST"])
def choose_singer():
    info['language'] = request.form['language']
    logging.info(f"Selected language: {info['language']}")
    return render_template('choose_singer.html', data=info['language'])

@app.route('/emotion_detect', methods=["POST"])
def emotion_detect():
    info['singer'] = request.form['singer']
    logging.info(f"Selected singer: {info['singer']}")

    image_data = request.form.get('image')
    found = False
    roi = None
    image_name = ""

    if image_data:
        # Decode base64 image data
        try:
            encoded_data = image_data.split(',')[1]
            nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
            frm = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            gray = cv2.cvtColor(frm, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, 1.4, 1)

            for x, y, w, h in faces:
                found = True
                roi = gray[y:y+h, x:x+w]
                image_name = f"face_{int(time.time())}.jpg"
                filename = f"static/{image_name}"
                cv2.imwrite(filename, roi)
                break
        except Exception as e:
            logging.error(f"Error processing image: {e}")

    if not found or roi is None:
        logging.warning("No face detected.")
        return render_template("emotion_detect.html", data="No face detected", youtube="#", spotify="#", image_name="")

    # Predict emotion
    roi = cv2.resize(roi, (48, 48))
    roi = roi / 255.0
    roi = np.reshape(roi, (1, 48, 48, 1))
    prediction = model.predict(roi)
    emotion = label_map[np.argmax(prediction)]
    logging.info(f"Detected emotion: {emotion}")

    # Generate links
    genre = emotion_genre_map.get(emotion, '')
    you_link = f"https://www.youtube.com/results?search_query={info['singer']}+{emotion}+{info['language']}+song"
    spo_link = f"https://open.spotify.com/search/{info['singer']}%20{genre}%20{info['language']}%20song"

    # Open links
    webbrowser.open(you_link)
    webbrowser.open(spo_link)

    # Save to database
    try:
        session_record = UserSession(language=info.get('language', ''), singer=info.get('singer', ''), emotion=emotion)
        db.session.add(session_record)
        db.session.commit()
        logging.info("Saved user session to database.")
    except Exception as e:
        logging.error(f"Failed to save session to DB: {e}")

    return render_template("emotion_detect.html", data=emotion, youtube=you_link, spotify=spo_link, image_name=image_name)

@app.route('/history')
def history():
    sessions = UserSession.query.order_by(UserSession.timestamp.desc()).all()
    history_html = "<h1>User Session History</h1><table border='1'><tr><th>ID</th><th>Language</th><th>Singer</th><th>Emotion</th><th>Timestamp</th></tr>"
    for s in sessions:
        history_html += f"<tr><td>{s.id}</td><td>{s.language}</td><td>{s.singer}</td><td>{s.emotion}</td><td>{s.timestamp}</td></tr>"
    history_html += "</table><br><a href='/'>Go Back</a>"
    return history_html

if __name__ == "__main__":
    app.run(debug=True)