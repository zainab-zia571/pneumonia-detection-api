# predict.py
import torch
from model import get_model
from utils import get_transforms
from PIL import Image
import sys

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
MODEL_PATH = "best_model.pth"

def load_model():
    model = get_model(num_classes=2, pretrained=False)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def predict_image(model, image_path):
    img = Image.open(image_path).convert("RGB")
    transform = get_transforms(IMG_SIZE, train=False)
    x = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        out = model(x)
        prob = torch.softmax(out, dim=1)[0].cpu().numpy()
        pred = int(prob.argmax())
    label = "PNEUMONIA" if pred==1 else "NORMAL"
    return label, prob.tolist()

if __name__ == "__main__":
    model = load_model()
    print("Enter path to chest x-ray image (jpg/png):")
    img_path = input().strip()
    if not img_path:
        print("No image provided. Exiting.")
        sys.exit(1)
    label, prob = predict_image(model, img_path)
    print(f"Prediction: {label}")
    print(f"Probabilities: NORMAL={prob[0]:.4f}, PNEUMONIA={prob[1]:.4f}")
