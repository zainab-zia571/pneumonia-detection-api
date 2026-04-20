# api.py
"""
FastAPI server that exposes the trained Pneumonia Detection model via REST API.

Endpoints:
    GET  /health          → server health check
    POST /predict         → predict from uploaded image file
    POST /predict-base64  → predict from base64-encoded image (for mobile apps)

Run:
    pip install fastapi uvicorn python-multipart
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Expose publicly for mobile testing (optional):
    ngrok http 8000
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import io
import base64
from PIL import Image

from model import get_model
from utils import get_transforms

# ─── Config ──────────────────────────────────────────────────────────────────
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "best_model.pth"
IMG_SIZE   = 224
CLASSES    = ["NORMAL", "PNEUMONIA"]

# ─── App setup ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Pneumonia Detection API",
    description="Upload a chest X-ray image and get a NORMAL / PNEUMONIA prediction.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Load model once at startup ──────────────────────────────────────────────
print(f"[INFO] Loading model on {DEVICE} …")
_model = get_model(num_classes=2, pretrained=False)
_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
_model.to(DEVICE)
_model.eval()
print("[INFO] Model ready.")

_transform = get_transforms(IMG_SIZE, train=False)


# ─── Helper ──────────────────────────────────────────────────────────────────
def run_inference(pil_image: Image.Image) -> dict:
    """Run the model on a PIL image and return prediction dict."""
    pil_image = pil_image.convert("RGB")
    tensor    = _transform(pil_image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out  = _model(tensor)
        prob = torch.softmax(out, dim=1)[0].cpu().numpy()
        pred = int(prob.argmax())

    return {
        "prediction":    CLASSES[pred],
        "is_pneumonia":  bool(pred == 1),
        "confidence":    round(float(prob[pred]) * 100, 2),
        "probabilities": {
            "NORMAL":    round(float(prob[0]) * 100, 2),
            "PNEUMONIA": round(float(prob[1]) * 100, 2),
        },
    }


# ─── Routes ──────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Health check – useful for mobile app to confirm server is reachable."""
    return {"status": "ok", "device": DEVICE}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict from a file upload (multipart/form-data).
    Accepts: image/jpeg, image/png
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (jpeg/png).")

    contents = await file.read()
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    result = run_inference(image)
    return result


class Base64Request(BaseModel):
    image_base64: str   # base64-encoded image data (no data URI prefix)


@app.post("/predict-base64")
def predict_base64(payload: Base64Request):
    """
    Predict from a base64-encoded image string.
    Handy for React Native / Expo apps that provide base64 from ImagePicker.

    Body (JSON):
        { "image_base64": "<base64 string>" }
    """
    # Strip data URI prefix if present  (e.g. "data:image/jpeg;base64,...")
    b64_data = payload.image_base64
    if "," in b64_data:
        b64_data = b64_data.split(",", 1)[1]

    try:
        image_bytes = base64.b64decode(b64_data)
        image       = Image.open(io.BytesIO(image_bytes))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image data.")

    result = run_inference(image)
    return result

if __name__ == "__main__":
    import uvicorn
    import os
    
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)