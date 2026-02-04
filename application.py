from flask import Flask, request, render_template, flash, redirect, url_for
from werkzeug.utils import secure_filename
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image
from io import BytesIO
import os
import uuid
import base64
import time
from datetime import datetime
from lime import lime_image
from skimage.segmentation import mark_boundaries
from flask import jsonify
from flask import Flask, render_template, request, redirect, flash
import sqlite3


# Initialize Flask app
application = Flask(__name__, 
                   static_url_path='', 
                   static_folder='static',
                   template_folder='templates')

# Set secret key for session management
application.secret_key = 'manas123xyz'  # Replace with a secure key
app = Flask(__name__)
app.secret_key = "secret123"   # REQUIRED for flash

# Path and model setup
model_path = ''  # Update with your model path
model = None

analysis_summaries = []
# Allowed file types - fixed the set definition
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png', 'gif', 'bmp'}

# Hardcoded class dictionary for Blood Group Detection
class_dictionary = {
    0: 'A+',
    1: 'A-',
    2: 'AB+',
    3: 'AB-',
    4: 'B+',
    5: 'B-',
    6: 'O+',
    7: 'O-'
}

# Image dimensions (update to match your model's input size)
IMG_HEIGHT, IMG_WIDTH = 128, 128

# Model map for selections
model_map = {
    'model1': 'models/My_low_acc_model_BGD.keras',
    'model2': 'models/My_high_acc_model_BGD.keras',
    'model3': 'models/My_custom_resnet_model_BGD.keras'
}

# Resize image based on model
model_input_sizes = {
    'model1': (128, 128),
    'model2': (128, 128),
    'model3': (128, 128),
    'hybrid': (128, 128)  # Default size for hybrid
}

# LIME Image Explainer setup
explainer = lime_image.LimeImageExplainer()

def allowed_file(filename):
    """Check if the file has an allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Image classification with model choice
def classify_with_model(image_path, model_path, input_size):
    try:
        print(f"[INFO] Loading model from: {model_path}")
        
        # Check if model file exists
        if not os.path.exists(model_path):
            print(f"[ERROR] Model file not found: {model_path}")
            return None, None, None
            
        img = Image.open(image_path).convert('RGB')
        img = img.resize(input_size)
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        model = tf.keras.models.load_model(model_path)
        probs = model.predict(img_array, verbose=0)

        if probs.shape[1] != len(class_dictionary):
            raise ValueError(f"Model output shape {probs.shape} does not match class dictionary ({len(class_dictionary)} classes).")

        pred = np.argmax(probs, axis=1)[0]
        conf = float(probs[0, pred])
        return class_dictionary[pred], conf, img_array[0]

    except Exception as e:
        print(f"[ERROR] classify_with_model failed: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def get_image_thumbnail(image):
    """Create thumbnail of image as base64"""
    try:
        image.thumbnail((400, 400), resample=Image.LANCZOS)
        image = image.convert("RGB")
        with BytesIO() as buffer:
            image.save(buffer, format='JPEG', quality=85)
            return base64.b64encode(buffer.getvalue()).decode('utf-8')
    except Exception as e:
        print(f"[ERROR] Failed to create thumbnail: {e}")
        return None

def generate_lime_overlay(image_array, model_instance):

    #creat database
    def create_history_table():
        import sqlite3
        conn = sqlite3.connect("patient.db")
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                age INTEGER,
                gender TEXT,
                mobile TEXT,
                blood_group TEXT,
                confidence REAL,
                model_used TEXT,
                date_time TEXT
            )
        """)
        conn.commit()
        conn.close()

    """Generate LIME explanation overlay"""
    try:
        explanation = explainer.explain_instance(
            image_array, 
            model_instance.predict, 
            top_labels=5, 
            hide_color=0, 
            num_samples=1000
        )
        temp, mask = explanation.get_image_and_mask(
            explanation.top_labels[0], 
            positive_only=False, 
            num_features=5, 
            hide_rest=False
        )
        img_boundaries = mark_boundaries(temp / 2 + 0.5, mask)
        return img_boundaries
    except Exception as e:
        print(f"[ERROR] Failed to generate LIME overlay: {e}")
        return None

# Route for handling image upload and prediction
@application.route('/', methods=['GET'])
def login():
    return render_template('login.html')


@application.route('/home', methods=['GET'])
def home():
    return render_template('home.html')

@application.route("/save", methods=["POST"])
def save():
    name = request.form["name"]
    age = request.form["age"]
    gender = request.form["gender"]
    mobile = request.form["mobile"]

    conn = sqlite3.connect("patient.db")
    cur = conn.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS patient (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        age TEXT,
        gender TEXT,
        mobile TEXT
    )""")
    cur.execute("INSERT INTO patient VALUES (NULL,?,?,?,?)",
                (name, age, gender, mobile))
    conn.commit()
    conn.close()

    flash("✅ Patient details saved successfully!")
    return redirect("/index")



@application.route('/index', methods=['GET', 'POST'])
def index():

    if request.method == 'POST':
        start_time = time.time()
        
        # Debug: print form data
        print(f"[DEBUG] Form data: {request.form}")
        print(f"[DEBUG] Files: {request.files}")
        
        # Check if file and model are present
        if 'blood_image' not in request.files:
            flash('No file part in the request.')
            return redirect(request.url)
            
        file = request.files['blood_image']
        model_name = request.form.get('model_name', 'model1')  # Default to model1
        
        # Check if file is selected
        if file.filename == '':
            flash('No file selected to upload.')
            return redirect(request.url)
        
        # Check if file is allowed
        if not allowed_file(file.filename):
            flash(f"Invalid file type. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}")
            return redirect(request.url)
        
        # Save the file
        try:
            filename = secure_filename(file.filename)
            file_tempname = uuid.uuid4().hex
            file_extension = os.path.splitext(filename)[1].lower()
            image_path = os.path.join('uploads', file_tempname + file_extension)
            
            # Ensure uploads directory exists
            os.makedirs('uploads', exist_ok=True)
            
            file.save(image_path)
            print(f"[INFO] File saved to: {image_path}")
            
        except Exception as e:
            flash(f"Error saving file: {str(e)}")
            return redirect(request.url)
        
        # Classify image with selected model
        label = None
        prediction_probability = 0.0
        image_data = None
        
        try:
            if model_name != 'hybrid':
                # Single model prediction
                model_path = model_map.get(model_name)
                if not model_path or not os.path.exists(model_path):
                    flash(f"Model file not found: {model_path}")
                    return redirect(request.url)
                    
                input_size = model_input_sizes.get(model_name, (128, 128))
                label, prediction_probability, img_array = classify_with_model(image_path, model_path, input_size)
                
            else:
                # Hybrid model prediction - average of all models
                predictions = []
                confidences = []
                
                for key, path in model_map.items():
                    if os.path.exists(path):
                        input_size = model_input_sizes.get(key, (128, 128))
                        label_i, conf_i, _ = classify_with_model(image_path, path, input_size)
                        if label_i is not None:
                            predictions.append(label_i)
                            confidences.append(conf_i)
                            print(f"[INFO] Model {key} prediction: {label_i} with confidence {conf_i}")
                
                if predictions:
                    # Get most common prediction
                    from collections import Counter
                    counter = Counter(predictions)
                    label = counter.most_common(1)[0][0]
                    prediction_probability = float(np.mean(confidences))
                    print(f"[INFO] Hybrid prediction: {label} with average confidence {prediction_probability}")
                else:
                    flash("All models failed to make predictions.")
                    return redirect(request.url)
            
            # Format confidence
            prediction_probability = round(float(prediction_probability), 4)
            
            # Create thumbnail for display
            orig_image = Image.open(image_path)
            image_data = get_image_thumbnail(orig_image)
            
            if not image_data:
                flash("Error processing image thumbnail.")
                return redirect(request.url)
                
        except Exception as e:
            flash(f"Error during classification: {str(e)}")
            print(f"[ERROR] Classification error: {e}")
            import traceback
            traceback.print_exc()
            return redirect(request.url)
        
        # Create result entry
        time_submitted = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        time_taken = round(time.time() - start_time, 2)
        
        result_row = {
            'time_submitted': time_submitted,
            'time_taken': time_taken,
            'image': image_data,
            'model_used': model_name,
            'label': label,
            'confidence': prediction_probability
        }
        
        analysis_summaries.append(result_row)
        # Keep only last 10 results
        if len(analysis_summaries) > 10:
            analysis_summaries.pop(0)
        
        # Sort by time (newest first)
        analysis_summaries.sort(key=lambda x: x['time_submitted'], reverse=True)
        
        return render_template('index.html', 
                             label=label, 
                             prob=prediction_probability,
                             image=image_data,
                             result_table=analysis_summaries)
    
    # GET request - show empty form
    return render_template('index.html', result_table=analysis_summaries)


@application.route('/explain', methods=['POST'])
def explain_lime():
    try:
        if not analysis_summaries:
            return jsonify({'success': False, 'error': 'No prediction available to explain.'})

        last_entry = analysis_summaries[0]
        image_data = last_entry['image']
        model_name = last_entry['model_used']
        
        # Get the model used for the last prediction
        if model_name != 'hybrid':
            model_path = model_map.get(model_name)
            if not os.path.exists(model_path):
                return jsonify({'success': False, 'error': f'Model file not found: {model_path}'})
            
            lime_model = tf.keras.models.load_model(model_path)
        else:
            # For hybrid, use the first model for LIME
            model_path = list(model_map.values())[0]
            if not os.path.exists(model_path):
                return jsonify({'success': False, 'error': 'Model file not found for LIME explanation.'})
            lime_model = tf.keras.models.load_model(model_path)

        # Decode and prepare image
        image_bytes = base64.b64decode(image_data)
        image_pil = Image.open(BytesIO(image_bytes)).resize((IMG_HEIGHT, IMG_WIDTH))
        img_array = image.img_to_array(image_pil) / 255.0

        # Generate LIME overlay
        lime_overlay = generate_lime_overlay(img_array, lime_model)
        if lime_overlay is None:
            return jsonify({'success': False, 'error': 'Failed to generate LIME explanation.'})

        # Convert to base64
        lime_overlay_image = Image.fromarray((lime_overlay * 255).astype(np.uint8))
        with BytesIO() as buffer:
            lime_overlay_image.save(buffer, format='PNG')
            lime_overlay_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

        return jsonify({'success': True, 'lime_overlay': lime_overlay_base64})

    except Exception as e:
        print(f"[ERROR] explain_lime: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})

# Handle 'filesize too large' errors
@application.errorhandler(413)
def http_413(e):
    print("[Error] Uploaded file too large.")
    flash('Uploaded file too large. Maximum size is 16MB.')
    return redirect(url_for('index'))

def download_models_if_missing():
    """Download models if they don't exist locally"""
    try:
        import requests
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
        
        # Model URLs (replace with actual URLs)
        model_urls = {
            'My_low_acc_model_BGD.keras': 'https://example.com/path/to/model1.keras',
            'My_high_acc_model_BGD.keras': 'https://example.com/path/to/model2.keras',
            'My_custom_resnet_model_BGD.keras': 'https://example.com/path/to/model3.keras'
        }
        
        for filename, url in model_urls.items():
            local_path = os.path.join('models', filename)
            if not os.path.exists(local_path):
                print(f"[INFO] Downloading {filename}...")
                try:
                    response = requests.get(url, timeout=30)
                    if response.status_code == 200:
                        with open(local_path, 'wb') as f:
                            f.write(response.content)
                        print(f"[INFO] Downloaded {filename}")
                    else:
                        print(f"[WARNING] Failed to download {filename}: HTTP {response.status_code}")
                        # Create dummy file for testing
                        if not os.path.exists(local_path):
                            create_dummy_model(local_path)
                except Exception as e:
                    print(f"[WARNING] Download failed for {filename}: {e}")
                    # Create dummy file for testing
                    if not os.path.exists(local_path):
                        create_dummy_model(local_path)
                        
    except ImportError:
        print("[WARNING] requests module not available. Skipping model download.")
        # Create dummy models for testing
        create_dummy_models()
    except Exception as e:
        print(f"[ERROR] Error in download_models_if_missing: {e}")
        create_dummy_models()

def create_dummy_model(filepath):
    """Create a dummy model file for testing"""
    try:
        with open(filepath, 'w') as f:
            f.write("Dummy model file - replace with actual model")
        print(f"[INFO] Created dummy model at {filepath}")
    except Exception as e:
        print(f"[ERROR] Failed to create dummy model: {e}")

def create_dummy_models():
    """Create dummy model files for all required models"""
    os.makedirs('models', exist_ok=True)
    for model_file in model_map.values():
        model_name = os.path.basename(model_file)
        local_path = os.path.join('models', model_name)
        if not os.path.exists(local_path):
            create_dummy_model(local_path)

def create_necessary_directories():
    """Create all necessary directories"""
    directories = ['static', 'templates', 'uploads', 'models']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    # Create static subdirectories
    os.makedirs('static/css', exist_ok=True)
    os.makedirs('static/js', exist_ok=True)
    os.makedirs('static/images', exist_ok=True)
    
    print("[INFO] Created necessary directories")
    create_history_table()

def create_history_table():
    conn = sqlite3.connect("patient.db")
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            age INTEGER,
            gender TEXT,
            mobile TEXT,
            blood_group TEXT,
            confidence REAL,
            model_used TEXT,
            date_time TEXT
        )
    """)
    conn.commit()
    conn.close()

@application.route("/download-history")
def download_history():
    import sqlite3, csv
    from flask import Response

    conn = sqlite3.connect("patient.db")
    cur = conn.cursor()
    cur.execute("SELECT * FROM history")
    rows = cur.fetchall()
    conn.close()

    def generate():
        data = csv.writer([])
        yield "ID,Name,Age,Gender,Mobile,Blood Group,Confidence,Model,Date Time\n"
        for row in rows:
            yield ",".join(map(str, row)) + "\n"

    return Response(
        generate(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=blood_group_history.csv"}
    )

@application.route('/history')
def history():
    conn = sqlite3.connect("patient.db")
    cur = conn.cursor()
    cur.execute("SELECT * FROM history ORDER BY id DESC")
    rows = cur.fetchall()
    conn.close()
    return render_template('history.html', rows=rows)


# Run the Flask application
if __name__ == "__main__":
    # Create necessary directories
    create_necessary_directories()
    
    # Download models if missing
    download_models_if_missing()
    
    # Load a default model for LIME (will load others as needed)
    try:
        # Try to load the custom resnet model as default
        default_model_path = 'models/My_custom_resnet_model_BGD.keras'
        if os.path.exists(default_model_path):
            print(f"[INFO] Loading default model: {default_model_path}")
            model = tf.keras.models.load_model(default_model_path)
        else:
            print("[WARNING] Default model not found. Some features may not work.")
            model = None
    except Exception as e:
        print(f"[ERROR] Failed to load default model: {e}")
        model = None
    
    # Run the application
    application.run(host='0.0.0.0', port=5000, debug=True)