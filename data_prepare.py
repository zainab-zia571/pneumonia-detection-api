# data_prepare.py
import os
import shutil
from datasets import load_dataset
from tqdm import tqdm
from PIL import Image
import numpy as np
import pandas as pd


# Choose local folder to save images
OUT_DIR = "data"
os.makedirs(OUT_DIR, exist_ok=True)

metadata_rows = []

def save_row_image(row, out_dir, prefix="", split="", source=""):
    img = row["image"]
    label_id = row["label"]
    label_name = "PNEUMONIA" if label_id == 1 else "NORMAL"

    target_dir = os.path.join(out_dir, label_name)
    os.makedirs(target_dir, exist_ok=True)

    fname = f"{prefix}_{row.get('idx', np.random.randint(1e9))}.jpg"
    path = os.path.join(target_dir, fname)

    img.convert("RGB").save(path)

    # 🔹 collect metadata
    metadata_rows.append({
        "filename": fname,
        "label": label_name,
        "label_id": label_id,
        "split": split,
        "source": source,
        "image_path": path
    })

    return path

def prepare_hf_vision_chest():
    # hf-vision/chest-xray-pneumonia
    ds = load_dataset("hf-vision/chest-xray-pneumonia")
    # This dataset already has splits train/validation/test and labels 'NORMAL'/'PNEUMONIA' as strings.
    out = {}
    for split in ds.keys():
        # create split dir
        split_dir = os.path.join(OUT_DIR, split)
        if os.path.exists(split_dir):
            shutil.rmtree(split_dir)
        os.makedirs(split_dir, exist_ok=True)
        # iterate
        for i, item in enumerate(tqdm(ds[split])):
            # item['image'] is PIL.Image, item['label'] is string like 'NORMAL' or 'PNEUMONIA'
            label_str = item.get("label")
            # normalize label to binary
            label = 0 if str(label_str).upper().startswith("NORMAL") else 1
            item["label"] = label
            item["idx"] = f"hf_{i}"
            save_row_image(
                item,
                split_dir,
                prefix=item["idx"],
                split=split,
                source="hf-vision"
            )
    print("hf-vision dataset prepared.")

def prepare_nih_small():
    # Sohaibsoussi/NIH-Chest-X-ray-dataset-small
    ds = load_dataset("Sohaibsoussi/NIH-Chest-X-ray-dataset-small")
    # The NIH small dataset's label field may be a sequence/multi-label. We'll treat
    # a row as PNEUMONIA if 'Pneumonia' (case-insensitive) appears in the labels; else NORMAL.
    for split in ds.keys():
        split_dir = os.path.join(OUT_DIR, split)
        os.makedirs(split_dir, exist_ok=True)
        for i, item in enumerate(tqdm(ds[split])):
            # this dataset's image is also in item['image']
            labels = item.get("labels") or item.get("labels_str") or item.get("label") or item.get("labels_list") or item.get("labels_text") 
            # labels can be a list of ints or strings; convert to str
            lab_s = str(labels).lower()
            label = 1 if "pneumonia" in lab_s else 0
            item["label"] = label
            item["idx"] = f"nih_{i}"
            save_row_image(
                item,
                split_dir,
                prefix=item["idx"],
                split=split,
                source="nih"
            )

    print("NIH small dataset prepared.")

if __name__ == "__main__":
    print("Preparing hf-vision chest dataset ...")
    prepare_hf_vision_chest()
    print("Preparing NIH small dataset ...")
    prepare_nih_small()
    print("All data prepared under the `data/` folder with splits train/validation/test.")
    df_meta = pd.DataFrame(metadata_rows)
    df_meta.to_csv("image_metadata.csv", index=False)
    print("image_metadata.csv saved successfully.")
