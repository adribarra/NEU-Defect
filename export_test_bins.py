"""Export the whole test set (360 images) as FP16 .bin inputs plus PyTorch reference outputs.

Output (data_test/):
    <name>.bin               64x64 FP16 normalized input (same format as data/*.bin)
    reference_outputs.json   same format as data/reference_outputs.json (true class + PyTorch probabilities)

Usage: python export_test_bins.py [--weights model.pth]
Needs torch + numpy (run it on your PC, then copy data_test/ to the virtual machine).
"""
import argparse
import json
import os

import numpy as np
import torch

from model_neu import Net
from neu_preprocess import CLASSES, load_norm, to_fp16_bin

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="model.pth")
ap.add_argument("--out", default="data_test")
args = ap.parse_args()

mean, std = load_norm()
d = np.load("prepared/test.npz")
x_u8, y, names = d["x"], d["y"], d["names"]

model = Net()
model.load_state_dict(torch.load(args.weights, map_location="cpu"))
model.eval()

os.makedirs(args.out, exist_ok=True)
refs = {}
for i in range(len(y)):
    stem = os.path.splitext(str(names[i]))[0]
    arr16 = to_fp16_bin(x_u8[i], os.path.join(args.out, stem + ".bin"), mean, std)
    # reference computed from the FP16-rounded input, exactly what the FPGA receives
    with torch.no_grad():
        p = model(torch.from_numpy(arr16.astype(np.float32)).reshape(1, 1, *x_u8[i].shape))[0].numpy()
    refs[stem] = {"true": CLASSES[int(y[i])], "pred": CLASSES[int(p.argmax())],
                  "probabilities": [round(float(v), 6) for v in p]}
with open(os.path.join(args.out, "reference_outputs.json"), "w") as f:
    json.dump({"classes": CLASSES, "samples": refs}, f, indent=1)
acc = np.mean([r["true"] == r["pred"] for r in refs.values()])
print(f"{len(refs)} test inputs written to {args.out}/ ; PyTorch accuracy on them: {acc:.4f}")
