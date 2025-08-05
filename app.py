# Import necessary libraries
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import base64
import io
from PIL import Image
import imutils

# Initialize the Flask application
app = Flask(__name__)
CORS(app) # Enable CORS for browser communication

# --- Model Configuration ---
# Define the path to the EAST text detector model
model_path = "frozen_east_text_detection.pb"
# The EAST model requires image dimensions to be multiples of 32
new_width = 320
new_height = 320

# Define the two output layer names for the EAST detector model that
# we are interested in -- the first is the output probabilities and the
# second can be used to derive the bounding box coordinates of text
layerNames = [
	"feature_fusion/Conv_7/Sigmoid",
	"feature_fusion/concat_3"]

# --- Load the pre-trained EAST model ---
try:
    print("[INFO] Loading EAST text detector...")
    net = cv2.dnn.readNet(model_path)
    print("[INFO] Text detector loaded successfully.")
except cv2.error as e:
    print(f"[ERROR] Could not load model. Make sure '{model_path}' is in the correct directory.")
    net = None

# --- Define the main route that renders the HTML page ---
@app.route('/')
def index():
    """Renders the main HTML page for the user interface."""
    return render_template('index.html')

# --- Define the API endpoint for text detection ---
@app.route('/detect_text', methods=['POST'])
def detect_text():
    """Receives an image, performs text detection, and returns the processed image."""
    if net is None:
        return jsonify({'error': 'Model not loaded. Check server logs.'}), 500

    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'error': 'Missing image data'}), 400
        
    image_data = data['image']

    # --- Decode the Base64 Image ---
    try:
        header, encoded = image_data.split(",", 1)
        decoded_image = base64.b64decode(encoded)
        image = Image.open(io.BytesIO(decoded_image))
        orig = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    except Exception as e:
        return jsonify({'error': f'Error decoding image: {str(e)}'}), 400

    (origH, origW) = orig.shape[:2]
    
    # Set the new width and height and then determine the ratio in change
    # for both the width and height
    rW = origW / float(new_width)
    rH = origH / float(new_height)

    # Resize the image and grab the new image dimensions
    image = cv2.resize(orig, (new_width, new_height))
    (H, W) = image.shape[:2]

    # --- Preprocess the Image and Perform Detection ---
    blob = cv2.dnn.blobFromImage(image, 1.0, (W, H),
        (123.68, 116.78, 103.94), swapRB=True, crop=False)
    net.setInput(blob)
    (scores, geometry) = net.forward(layerNames)

    # Grab the number of rows and columns from the scores volume, then
    # initialize our set of bounding box rectangles and corresponding
    # confidence scores
    (numRows, numCols) = scores.shape[2:4]
    rects = []
    confidences = []

    # Loop over the number of rows
    for y in range(0, numRows):
        scoresData = scores[0, 0, y]
        xData0 = geometry[0, 0, y]
        xData1 = geometry[0, 1, y]
        xData2 = geometry[0, 2, y]
        xData3 = geometry[0, 3, y]
        anglesData = geometry[0, 4, y]

        # Loop over the number of columns
        for x in range(0, numCols):
            if scoresData[x] < 0.5: # Filter out weak detections
                continue

            (offsetX, offsetY) = (x * 4.0, y * 4.0)
            angle = anglesData[x]
            cos = np.cos(angle)
            sin = np.sin(angle)
            h = xData0[x] + xData2[x]
            w = xData1[x] + xData3[x]

            endX = int(offsetX + (cos * xData1[x]) + (sin * xData2[x]))
            endY = int(offsetY - (sin * xData1[x]) + (cos * xData2[x]))
            startX = int(endX - w)
            startY = int(endY - h)
            
            rects.append((startX, startY, endX, endY))
            confidences.append(scoresData[x])

    # Apply non-maxima suppression to suppress weak, overlapping bounding boxes
    boxes = imutils.object_detection.non_max_suppression(np.array(rects), probs=confidences)

    # Loop over the bounding boxes and draw them on the image
    for (startX, startY, endX, endY) in boxes:
        startX = int(startX * rW)
        startY = int(startY * rH)
        endX = int(endX * rW)
        endY = int(endY * rH)
        cv2.rectangle(orig, (startX, startY), (endX, endY), (0, 255, 0), 2)

    # --- Encode the Processed Image back to Base64 ---
    processed_image_pil = Image.fromarray(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
    buffered = io.BytesIO()
    processed_image_pil.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")

    return jsonify({'image': 'data:image/jpeg;base64,' + img_str})

# --- Run the Flask App ---
if __name__ == '__main__':
    app.run(debug=True)
