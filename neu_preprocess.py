"""Shared preprocessing for the NEU surface-defect FPGA AI lab.

Every stage (training, ONNX check, emulation, board demo) must use this module so that
the FP16 input fed to the FPGA is identical to what the model saw in training.

Pipeline: any image -> grayscale (uint8) -> resize to IMG_SIZE x IMG_SIZE -> /255
          -> (x - mean) / std -> float16, layout HWC (C = 1, so same as flat HxW).
"""
import json
import os

import numpy as np
from PIL import Image

IMG_SIZE = 64
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
RESAMPLE = Image.BILINEAR  # PIL applies antialiasing when downscaling

HERE = os.path.dirname(os.path.abspath(__file__))
NORM_FILE = os.path.join(HERE, "prepared", "norm.json")


def load_gray_resized(path_or_img, size=IMG_SIZE):
    """Return a uint8 array of shape (size, size)."""
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    img = img.convert("L").resize((size, size), RESAMPLE)
    return np.asarray(img, dtype=np.uint8)


def load_norm(path=NORM_FILE):
    with open(path) as f:
        d = json.load(f)
    return d["mean"], d["std"]


def normalize(gray_u8, mean, std):
    """uint8 (H, W) -> float32 (H, W) normalized."""
    return (gray_u8.astype(np.float32) / 255.0 - mean) / std


def to_fp16_bin(gray_u8, out_path, mean, std):
    """Write the HWC FP16 file consumed by dla_benchmark / the board (H*W*2 bytes)."""
    arr = normalize(gray_u8, mean, std).astype(np.float16)
    arr.tofile(out_path)
    return arr


def image_to_fp16_bin(in_path, out_path, size=IMG_SIZE):
    mean, std = load_norm()
    return to_fp16_bin(load_gray_resized(in_path, size), out_path, mean, std)
