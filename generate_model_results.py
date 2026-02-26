import os
import torch
import pandas as pd
from utils import XRayFolderDataset, get_transforms
from model import get_model

# ------------------ CONFIG ------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224
DATA_DIR = "data"
MODEL_PATH = "best_model.pth"
BATCH_SIZE = 16
# --------------------------------------------

# Load model
model = get_model(num_classes=2, pretrained=False)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# Load test dataset
test_dataset = XRayFolderDataset(os.path.join(DATA_DIR, "test"), transform=get_transforms(IMG_SIZE, train=False))
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Softmax for confidence
softmax = torch.nn.Softmax(dim=1)

results = []

with torch.no_grad():
    for i, (x, y) in enumerate(test_loader):
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        out = model(x)
        probs = softmax(out)
        preds = torch.argmax(probs, dim=1)

        for j in range(x.size(0)):
            filename = test_dataset.samples[i*BATCH_SIZE + j][0].split(os.sep)[-1]
            true_label = y[j].item()
            pred_label = preds[j].item()
            confidence = probs[j][pred_label].item()
            correct = int(true_label == pred_label)
            results.append({
                "filename": filename,
                "true_label": "NORMAL" if true_label==0 else "PNEUMONIA",
                "predicted_label": "NORMAL" if pred_label==0 else "PNEUMONIA",
                "confidence": confidence,
                "correct": correct
            })

# Save CSV
df_results = pd.DataFrame(results)
df_results.to_csv("model_results.csv", index=False)
print("model_results.csv saved successfully!")
