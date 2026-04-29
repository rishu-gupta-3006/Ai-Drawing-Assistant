"""
build_index.py — Build 50k COCO Embedding Index (Run ONCE)
===========================================================
Downloads COCO caption annotations (~241MB) and encodes
50,000 captions into 384-d sentence-transformer embeddings.
Saves the index as image_index.pkl (~750MB).

Run on:
  - Google Colab (GPU recommended, ~1 min)
  - Any PC/Mac  (CPU, ~4-6 min)
  - Jetson Nano  (CPU, ~15-20 min)

Usage:
  python build_index.py [--out ./image_index.pkl]
"""

import os
import json
import zipfile
import pickle
import argparse
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────
ANN_DIR    = "./annotations"
COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
TRAIN_LIMIT = 45_000
VAL_LIMIT   = 5_000


def download_annotations(ann_dir: str):
    zip_path = "./coco_annotations.zip"
    train_file = os.path.join(ann_dir, "captions_train2017.json")

    if os.path.exists(train_file):
        print("Step 1/3: ✅ Annotations already present — skipping download.")
        return

    os.makedirs(ann_dir, exist_ok=True)
    print("Step 1/3: Downloading COCO annotations (~241MB)...")
    r = requests.get(COCO_ANN_URL, stream=True)
    total = int(r.headers.get("content-length", 0))
    done = 0
    with open(zip_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"  {done * 100 // total}%  ({done // 1024 // 1024}MB / {total // 1024 // 1024}MB)", end="\r")
    print()
    print("  Extracting...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(".")
    os.remove(zip_path)
    print("  ✅ Annotations extracted")


def build_caption_list(ann_dir: str):
    print("\nStep 2/3: Building 50k caption list...")
    entries = []

    # Train captions — 45k unique images
    with open(os.path.join(ann_dir, "captions_train2017.json")) as f:
        train = json.load(f)
    img_map = {img["id"]: img for img in train["images"]}
    seen = {}
    for ann in train["annotations"]:
        iid = ann["image_id"]
        if iid not in seen:
            img = img_map[iid]
            seen[iid] = True
            entries.append({
                "id":      iid,
                "file":    img["file_name"],
                "caption": ann["caption"].strip(),
                "split":   "train2017",
            })
        if len(entries) >= TRAIN_LIMIT:
            break
    print(f"  train2017: {len(entries)} images")

    # Val captions — 5k unique images
    with open(os.path.join(ann_dir, "captions_val2017.json")) as f:
        val = json.load(f)
    img_map_v = {img["id"]: img for img in val["images"]}
    seen_v = {}
    for ann in val["annotations"]:
        iid = ann["image_id"]
        if iid not in seen_v:
            img = img_map_v[iid]
            seen_v[iid] = True
            entries.append({
                "id":      iid,
                "file":    img["file_name"],
                "caption": ann["caption"].strip(),
                "split":   "val2017",
            })
        if len(seen_v) >= VAL_LIMIT:
            break
    print(f"  val2017:   {len(seen_v)} images added")
    print(f"  ✅ Total:  {len(entries)} entries")
    return entries


def encode_and_save(entries: list, out_path: str):
    print("\nStep 3/3: Encoding 50k captions with sentence-transformers...")
    print("  Model: all-MiniLM-L6-v2 (fast, 80MB)")

    model = SentenceTransformer("all-MiniLM-L6-v2")
    captions = [e["caption"] for e in entries]
    splits   = [e["split"]   for e in entries]
    files    = [e["file"]    for e in entries]

    print("  Encoding (batch_size=256)... ~1 min GPU / 4-6 min CPU")
    embeddings = model.encode(
        captions,
        batch_size=256,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    index_data = {
        "embeddings": embeddings,
        "captions":   captions,
        "files":      files,
        "splits":     splits,
    }
    with open(out_path, "wb") as f:
        pickle.dump(index_data, f)

    size_mb = os.path.getsize(out_path) // 1024 // 1024
    print(f"\n✅ Index saved: {out_path} ({size_mb} MB)")
    print(f"✅ {len(entries):,} images indexed and ready!")
    print("\n👉 Now run:  python app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build COCO 50k embedding index")
    parser.add_argument("--out", default="./image_index.pkl", help="Output .pkl path")
    args = parser.parse_args()

    download_annotations(ANN_DIR)
    entries = build_caption_list(ANN_DIR)
    encode_and_save(entries, args.out)
