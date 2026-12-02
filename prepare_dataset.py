"""Prepare the NEU-CLS dataset for training and for the FPGA AI Suite flow.

Input  (dataset/): {train,validation}/images/<class>/<class>_<n>.jpg   (200x200)
Output (prepared/):
    train.npz / val.npz / test.npz   x: uint8 (N, 64, 64), y: int64 (N,), names: file names
    classes.json                     class index -> name
    norm.json                        mean / std of the train set (pixel range 0..1)
    split.json                       exact file lists, for reproducibility
Output (data/):
    <class>_<n>.bmp                  original 200x200 gray test samples (board demo input)
    <class>_<n>.bin                  matching 64x64 FP16 normalized input (HWC)
    samples.json                     sample -> class mapping

Split: the provided `validation` folder is used as the held-out TEST set (60/class).
       From `train` (240/class) we take VAL_PER_CLASS per class (fixed seed) for validation.

Usage: python prepare_dataset.py [--dataset dataset] [--seed 1] [--samples-per-class 3]
"""
import argparse
import json
import os
import random

import numpy as np
from PIL import Image

from neu_preprocess import CLASSES, IMG_SIZE, load_gray_resized, normalize, to_fp16_bin

VAL_PER_CLASS = 40


def list_split(root, split):
    items = []
    for ci, cname in enumerate(CLASSES):
        d = os.path.join(root, split, "images", cname)
        if not os.path.isdir(d):
            raise SystemExit(f"Missing class folder: {d}")
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                items.append((os.path.join(d, fn), ci))
    return items


def to_arrays(items):
    x = np.stack([load_gray_resized(p) for p, _ in items])
    y = np.array([c for _, c in items], dtype=np.int64)
    names = np.array([os.path.basename(p) for p, _ in items])
    return x, y, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--out", default="prepared")
    ap.add_argument("--samples-dir", default="data")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--samples-per-class", type=int, default=3)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    train_all = list_split(args.dataset, "train")
    test = list_split(args.dataset, "validation")

    # Stratified train/val split
    train, val = [], []
    for ci in range(len(CLASSES)):
        cls_items = [it for it in train_all if it[1] == ci]
        rng.shuffle(cls_items)
        val += cls_items[:VAL_PER_CLASS]
        train += cls_items[VAL_PER_CLASS:]
    rng.shuffle(train)

    os.makedirs(args.out, exist_ok=True)
    arrays = {}
    for name, items in (("train", train), ("val", val), ("test", test)):
        x, y, names = to_arrays(items)
        arrays[name] = (x, y)
        np.savez_compressed(os.path.join(args.out, f"{name}.npz"), x=x, y=y, names=names)
        print(f"{name:5s}: {len(y):5d} images, per class {np.bincount(y, minlength=len(CLASSES)).tolist()}")

    # Normalization stats from the training set only
    xt = arrays["train"][0].astype(np.float32) / 255.0
    mean, std = float(xt.mean()), float(xt.std())
    with open(os.path.join(args.out, "norm.json"), "w") as f:
        json.dump({"mean": mean, "std": std, "img_size": IMG_SIZE}, f, indent=2)
    with open(os.path.join(args.out, "classes.json"), "w") as f:
        json.dump({i: c for i, c in enumerate(CLASSES)}, f, indent=2)
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump({k: [os.path.basename(p) for p, _ in v]
                   for k, v in (("train", train), ("val", val), ("test", test))}, f, indent=1)
    print(f"norm : mean={mean:.5f} std={std:.5f}")

    # Sample inputs for emulation / board: first N test images of each class
    os.makedirs(args.samples_dir, exist_ok=True)
    samples = {}
    for ci, cname in enumerate(CLASSES):
        picks = [it for it in test if it[1] == ci][: args.samples_per_class]
        for path, _ in picks:
            stem = os.path.splitext(os.path.basename(path))[0]
            gray_full = Image.open(path).convert("L")
            gray_full.save(os.path.join(args.samples_dir, stem + ".bmp"))
            to_fp16_bin(load_gray_resized(path), os.path.join(args.samples_dir, stem + ".bin"), mean, std)
            samples[stem] = {"class_index": ci, "class_name": cname}
    with open(os.path.join(args.samples_dir, "samples.json"), "w") as f:
        json.dump(samples, f, indent=1)
    print(f"samples: {len(samples)} BMP + FP16 bins in {args.samples_dir}/ "
          f"({IMG_SIZE * IMG_SIZE * 2} bytes per .bin)")


if __name__ == "__main__":
    main()
