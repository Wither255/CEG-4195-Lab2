import os
import io
import torch
import numpy as np
from flask import Flask, request, jsonify, abort
from PIL import Image
from dotenv import load_dotenv
from torchvision import transforms
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

# 1. Secrets Injection: Load environment variables
load_dotenv()
API_SECRET_KEY = os.getenv("API_SECRET_KEY", "default_unsafe_key")
MODEL_PATH = os.getenv("MODEL_PATH", "segmentation_model.pth")

app = Flask(__name__)

# Load Segmentation Model (Replacing the HF Text Classifier)
device = torch.device('cpu')
model = deeplabv3_mobilenet_v3_large(num_classes=2) # 2 classes: Background vs House
# Note: In a real scenario, you would load state_dict here if the file exists:
# if os.path.exists(MODEL_PATH): model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

preprocess = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def require_api_key(func):
    def wrapper(*args, **kwargs):
        provided_key = request.headers.get("x-api-key")
        if provided_key != API_SECRET_KEY:
            abort(401, description="Invalid or missing API Key")
        return func(*args, **kwargs)
    wrapper.__name__ = func.__name__
    return wrapper

@app.route("/predict", methods=["POST"])
@require_api_key
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
    
    file = request.files['file']
    img = Image.open(file.stream).convert('RGB')
    input_tensor = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)['out'][0]
        prediction = output.argmax(0).byte().cpu().numpy()

    # Calculate house pixels as a simple metric to return
    house_pixels = int(np.sum(prediction == 1))
    
    return jsonify({
        "status": "success",
        "house_pixels_detected": house_pixels,
        "message": "Segmentation mask generated successfully."
    })

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)