import base64
import cv2
import numpy as np
import mysql.connector
import datetime
import time
import os
import requests
from functools import wraps
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from werkzeug.security import generate_password_hash, check_password_hash
from ultralytics import YOLO

app = Flask(__name__)
app.secret_key = 'super_secret_key_change_me'

# --- DATABASE CONFIGURATION ---
db_config = {
    'user': 'root',
    'password': '1234',  # <--- MAKE SURE THIS IS CORRECT
    'host': 'localhost',
    'database': 'road_damage_db'
}

# --- LOAD MODEL ---
try:
    print("Loading model...")
    model = YOLO("best.pt")
except Exception as e:
    print(f"Error loading custom model: {e}")
    model = YOLO("yolov8n.pt")

def get_db_connection():
    try:
        conn = mysql.connector.connect(**db_config)
        return conn
    except mysql.connector.Error as err:
        print(f"❌ DB ERROR: {err}")
        return None

def get_user_db_connection(user_id):
    if not user_id:
        return None
    db_name = f"user_{user_id}_db"
    user_db_config = db_config.copy()
    user_db_config['database'] = db_name
    try:
        conn = mysql.connector.connect(**user_db_config)
        return conn
    except mysql.connector.Error as err:
        print(f"❌ User DB ERROR ({db_name}): {err}")
        return None

def init_user_db(user_id):
    base_config = db_config.copy()
    base_config.pop('database', None)
    db_name = f"user_{user_id}_db"
    try:
        conn = mysql.connector.connect(**base_config)
        c = conn.cursor()
        c.execute(f"CREATE DATABASE IF NOT EXISTS {db_name}")
        c.execute(f"USE {db_name}")
        c.execute('''CREATE TABLE IF NOT EXISTS detections (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        timestamp VARCHAR(255),
                        latitude FLOAT,
                        longitude FLOAT,
                        class_name VARCHAR(255),
                        severity VARCHAR(50),
                        bbox_area_pct FLOAT,
                        image_path VARCHAR(255),
                        location_name VARCHAR(255)
                    )''')
        conn.commit()
        c.close()
        conn.close()
    except mysql.connector.Error as e:
        print(f"❌ Init User DB Error ({db_name}): {e}")

def init_db():
    base_config = db_config.copy()
    base_config.pop('database', None)
    try:
        conn = mysql.connector.connect(**base_config)
        c = conn.cursor()
        c.execute(f"CREATE DATABASE IF NOT EXISTS {db_config['database']}")
        conn.commit()
        c.close()
        conn.close()
    except mysql.connector.Error as e:
        print(f"❌ Main DB Creation Error: {e}")

    conn = get_db_connection()
    if conn:
        try:
            c = conn.cursor()
            # Create users table
            c.execute('''CREATE TABLE IF NOT EXISTS users (
                            id INT AUTO_INCREMENT PRIMARY KEY,
                            username VARCHAR(255) UNIQUE NOT NULL,
                            password_hash VARCHAR(255) NOT NULL,
                            email VARCHAR(255),
                            mobile VARCHAR(50)
                        )''')
            conn.commit()
            c.close()
            conn.close()
        except mysql.connector.Error as e:
            print(f"❌ Init DB Error: {e}")

# Initialize DB structure on startup
init_db()

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        email = request.form.get('email', '')
        mobile = request.form['mobile']
        
        conn = get_db_connection()
        if not conn:
            return render_template('register.html', error="Database connection failed.")
            
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username=%s", (username,))
        if c.fetchone():
            conn.close()
            return render_template('register.html', error="Username already exists!")
            
        hashed_pw = generate_password_hash(password)
        c.execute("INSERT INTO users (username, password_hash, email, mobile) VALUES (%s, %s, %s, %s)",
                  (username, hashed_pw, email, mobile))
                  
        # Get the newly created user_id
        user_id = c.lastrowid
        
        conn.commit()
        c.close()
        conn.close()
        
        # Initialize the user's specific database
        init_user_db(user_id)
        
        return render_template('login.html', success="Account created! Please log in.")
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        if not conn:
            return render_template('login.html', error="Database connection failed.")
            
        c = conn.cursor()
        c.execute("SELECT id, password_hash FROM users WHERE username=%s", (username,))
        user = c.fetchone()
        c.close()
        conn.close()
        
        if user and check_password_hash(user[1], password):
            session['user_id'] = user[0]
            session['username'] = username
            
            # Ensure the user's personal database exists for backwards compatibility
            init_user_db(user[0])
            
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error="Invalid username or password.")
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        return render_template('forgot_password.html', message="Reset instructions sent to your contact info.")
    return render_template('forgot_password.html')

@app.route('/')
@login_required
def index():
    return render_template('index.html', username=session.get('username'))

@app.route('/detect', methods=['POST'])
@login_required
def detect():
    try:
        # 1. Parse Data
        data = request.json
        image_data = data['image']
        lat = data['lat']
        lng = data['lng']

        # 2. Decode Image
        encoded_data = image_data.split(',')[1]
        nparr = np.frombuffer(base64.b64decode(encoded_data), np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # Reverse Geocoding for location name
        location_name = "Unknown Location"
        try:
            # Using Nominatim API (OpenStreetMap)
            url = f"https://nominatim.openstreetmap.org/reverse?format=json&lat={lat}&lon={lng}&zoom=18&addressdetails=1"
            headers = {'User-Agent': 'RoadDamageDetector/1.0'}
            response = requests.get(url, headers=headers, timeout=5)
            if response.status_code == 200:
                data = response.json()
                location_name = data.get('display_name', 'Unknown Location')
        except Exception as e:
            print(f"Geocoding Error: {e}")
        
        # 3. Calculations
        img_h, img_w = img.shape[:2]
        total_img_area = img_h * img_w
        
        # 4. Run Model
        results = model(img)
        
        detections = []
        found_damage = False
        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        conn = get_user_db_connection(session.get('user_id'))
        cursor = conn.cursor() if conn else None

        for result in results:
            for box in result.boxes:
                # INCREASED CONFIDENCE: Only accept if model is 50% sure
                if box.conf[0] > 0.5:
                    
                    # Geometry Calculations
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    box_area = (x2 - x1) * (y2 - y1)
                    area_pct = (box_area / total_img_area) * 100
                    
                    # --- THE FIX: FILTER OUT LOW SEVERITY ---
                    if area_pct < 2.0:
                        continue  # SKIP this detection (Don't save, Don't show)

                    # Determine Severity (Only Medium & High remain)
                    if area_pct < 15.0:
                        severity = "Medium"
                        color = "gold"
                    else:
                        severity = "High"
                        color = "red"

                    # If we reached here, it is a VALID (Medium/High) detection
                    found_damage = True
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    
                    # 5. SAVE TO DATABASE
                    if cursor:
                        try:
                            # Save image
                            filename = f"damage_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}_{class_id}.jpg"
                            filepath = os.path.join('static', 'uploads', filename)
                            cv2.imwrite(filepath, img)

                            query = """INSERT INTO detections 
                                       (timestamp, latitude, longitude, class_name, severity, bbox_area_pct, image_path, location_name) 
                                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"""
                            values = (current_time, lat, lng, class_name, severity, area_pct, filepath, location_name)
                            cursor.execute(query, values)
                            print(f"✅ SAVED: {severity} Severity {class_name} at {location_name}")
                        except Exception as e:
                            print(f"❌ INSERT FAILED: {e}")

                    detections.append({
                        "class": class_name,
                        "severity": severity,
                        "color": color,
                        "area_pct": round(area_pct, 2),
                        "timestamp": current_time,
                        "location_name": location_name
                    })

        if conn:
            conn.commit()
            cursor.close()
            conn.close()

        # 6. Determine Color for Map Marker
        final_color = "blue" # Default hidden
        final_severity = "None"
        
        if found_damage:
            if any(d['color'] == 'red' for d in detections):
                final_color = 'red'
                final_severity = 'High'
            else:
                final_color = 'gold'
                final_severity = 'Medium'

        return jsonify({
            "damage_found": found_damage,
            "detections": detections,
            "marker_color": final_color,
            "severity_label": final_severity,
            "lat": lat,
            "lng": lng,
            "timestamp": current_time
        })

    except Exception as e:
        print(f"SERVER ERROR: {e}")
        return jsonify({"error": str(e)})

@app.route('/dashboard')
@login_required
def dashboard():
    conn = get_user_db_connection(session.get('user_id'))
    detections = []
    if conn:
        try:
            c = conn.cursor(dictionary=True)
            c.execute("SELECT * FROM detections ORDER BY timestamp DESC")
            detections = c.fetchall()
            c.close()
            conn.close()
        except Exception as e:
            print(f"Dashboard Query Error: {e}")
            
    return render_template('dashboard.html', detections=detections, username=session.get('username'))

@app.route('/delete_detection/<int:detection_id>', methods=['POST'])
@login_required
def delete_detection(detection_id):
    conn = get_user_db_connection(session.get('user_id'))
    if conn:
        try:
            c = conn.cursor()
            # Get image path before deleting
            c.execute("SELECT image_path FROM detections WHERE id=%s", (detection_id,))
            result = c.fetchone()
            
            if result:
                image_path = result[0]
                # Delete from database
                c.execute("DELETE FROM detections WHERE id=%s", (detection_id,))
                conn.commit()
                
                # Delete file if it exists
                if image_path and os.path.exists(image_path):
                    os.remove(image_path)
                    print(f"Deleted image file: {image_path}")
                    
            c.close()
            conn.close()
            return jsonify({"success": True})
        except Exception as e:
            print(f"Delete Error: {e}")
            return jsonify({"success": False, "error": str(e)}), 500
    return jsonify({"success": False, "error": "Database error"}), 500

if __name__ == '__main__':
    # Ensure upload directory exists
    os.makedirs(os.path.join('static', 'uploads'), exist_ok=True)
    app.run(debug=True, port=5000)