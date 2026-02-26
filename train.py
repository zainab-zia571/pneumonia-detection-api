# train.py
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from utils import XRayFolderDataset, get_transforms, plot_class_balance, plot_training, show_confusion, seed_everything
from model import get_model
from sklearn.metrics import accuracy_score
from tqdm import tqdm
import numpy as np

seed_everything(42)

DATA_DIR = "data"  # created by data_prepare.py
BATCH_SIZE = 16
IMG_SIZE = 224
EPOCHS = 8
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)

def make_loaders():
    train_ds = XRayFolderDataset(os.path.join(DATA_DIR, "train"), transform=get_transforms(IMG_SIZE, train=True))
    val_ds = XRayFolderDataset(os.path.join(DATA_DIR, "validation"), transform=get_transforms(IMG_SIZE, train=False))
    test_ds = XRayFolderDataset(os.path.join(DATA_DIR, "test"), transform=get_transforms(IMG_SIZE, train=False))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    return train_loader, val_loader, test_loader

def evaluate(model, loader):
    model.eval()
    ys, preds = [], []
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    with torch.no_grad():
        for x,y in loader:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            out = model(x)
            loss = loss_fn(out, y)
            total_loss += loss.item()*x.size(0)
            pred = torch.argmax(out, dim=1)
            ys.extend(y.cpu().numpy().tolist())
            preds.extend(pred.cpu().numpy().tolist())
    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(ys, preds)
    return avg_loss, acc, ys, preds

def train():
    train_loader, val_loader, test_loader = make_loaders()
    print("Train size:", len(train_loader.dataset))
    plot_class_balance(os.path.join(DATA_DIR, "train"))
    model = get_model(num_classes=2, pretrained=True).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.CrossEntropyLoss()
    best_val_acc = 0.0
    history = {'train_loss':[], 'val_loss':[], 'train_acc':[], 'val_acc':[]}

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        ys, preds = [], []
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for x,y in loop:
            x = x.to(DEVICE)
            y = y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()*x.size(0)
            pred = torch.argmax(out, dim=1)
            ys.extend(y.cpu().numpy().tolist())
            preds.extend(pred.cpu().numpy().tolist())
            loop.set_postfix(loss=loss.item())
        train_loss = running_loss / len(train_loader.dataset)
        train_acc = accuracy_score(ys, preds)

        val_loss, val_acc, _, _ = evaluate(model, val_loader)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

        # save best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            print("Saved best_model.pth")

    # final evaluation on test
    model.load_state_dict(torch.load("best_model.pth"))
    test_loss, test_acc, ys, preds = evaluate(model, test_loader)
    print("Test results:", test_loss, test_acc)
    show_confusion(ys, preds)
    plot_training(history)

if __name__ == "__main__":
    train()
