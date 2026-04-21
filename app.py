from flask import Flask, request, jsonify, send_from_directory
import os
import cv2
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = "uploads"
RESULT_FOLDER = "results"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

def detect_defect(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Strong edge detection (more sensitive)
    edges = cv2.Canny(gray, 30, 100)

    # Detect lines (MAIN SIGNAL)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=50,
        minLineLength=30,   # 👈 VERY IMPORTANT (detect small cracks)
        maxLineGap=10
    )

    line_count = 0 if lines is None else len(lines)

    print("Lines detected:", line_count)

    # PRIORITY: cracks & scratches FIRST
    if line_count > 30:
        return "Crack", min(95, int(70 + line_count))

    elif line_count > 10:
        return "Scratch", min(90, int(60 + line_count))

    #  Dent only if NO lines at all
    # (prevents phone cracks being labeled as dent)
    elif line_count < 5:
        # check darkness only if almost no lines
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY_INV)

        dark_pixels = np.sum(thresh > 0)
        total_pixels = image.shape[0] * image.shape[1]
        dark_ratio = dark_pixels / total_pixels

        print("Dark ratio:", dark_ratio)

        if dark_ratio > 0.3:
            return "Dent", 80

    return "No Defect", 90


def generate_description(result, confidence):
    if result == "Crack":
        return "Visible structural damage detected. Needs inspection."
    elif result == "Scratch":
        return "Surface damage detected. Mostly cosmetic."
    elif result == "Dent":
        return "Deformation detected. May affect structure."
    else:
        return "No visible defects. Product looks fine."
    
def get_severity(confidence):
    if confidence > 85:
        return "High"
    elif confidence > 65:
        return "Medium"
    else:
        return "Low"


def get_status(confidence):
    if confidence > 80:
        return "Fail"
    elif confidence > 60:
        return "Warning"
    else:
        return "Pass"

@app.route('/predict', methods=['POST'])
def predict():
    print("Processing started...")

    try:
        file = request.files.get('image')

        if file is None or file.filename == "":
            return jsonify({"error": "No image uploaded"}), 400

        #  READ IMAGE DIRECTLY (FIXED)
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({"error": "Invalid image format"}), 400

        #  Resize (faster)
        image = cv2.resize(image, (500, 500))

        h, w = image.shape[:2]
        x1, y1 = int(w * 0.3), int(h * 0.3)
        x2, y2 = int(w * 0.7), int(h * 0.7)

        roi = image[y1:y2, x1:x2]

        result, confidence = detect_defect(roi)
        description = generate_description(result, confidence)

        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 2)

        output_path = os.path.join(RESULT_FOLDER, "output.jpg")
        cv2.imwrite(output_path, image)

        print("Processing finished....")

        return jsonify({
            "defect": str(result),              # match frontend
            "confidence": int(confidence), 
            "severity" : get_severity(confidence),
            "status": get_status(confidence),
            "message": f"{result} detected",
            "image_url": "/results/output.jpg"
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({"error": str(e)}), 500


@app.route('/results/<filename>')
def get_image(filename):
    return send_from_directory(RESULT_FOLDER, filename)


from flask import render_template

@app.route('/')
def home():
    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)