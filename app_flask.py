from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads/'


# Load your trained model here
MODEL_PATH = 'model.h5'
model = load_model(MODEL_PATH)

def predict_image(file_path):
    img = load_img(file_path, target_size=(64, 64))
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0) / 255.0
    result = model.predict(x)
    # Assuming binary classification: 0 = cat, 1 = dog
    return 'dog' if result[0][0] > 0.5 else 'cat'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    file.save(file_path)
    return jsonify({'filename': filename})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    filename = data.get('filename')
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    prediction = predict_image(file_path)
    return jsonify({'prediction': prediction})

if __name__ == '__main__':
    app.run(debug=True)
