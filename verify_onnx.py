"""Check that the exported ONNX model matches PyTorch, and write reference outputs.

1. ONNX Runtime vs PyTorch on the whole test set (max |difference| and prediction agreement).
2. Reference probabilities for the sample inputs in data/*.bin, saved to
   data/reference_outputs.json - later compared with the emulation / board output.
   The .bin files are read as FP16 exactly like dla_benchmark and the board do.

Usage: python verify_onnx.py [--onnx Defect-classifier.onnx] [--weights model.pth]
Optional: add --ir Defect-classifier.xml to also compare the OpenVINO IR (needs openvino).
"""
import sys

# The CoreDLA openvino module must be imported BEFORE torch/numpy/onnxruntime, otherwise it
# fails with "Another python module imported before openvino loaded libstdc++".
if "--ir" in sys.argv:
    import openvino as ov

import argparse
import json
import os

import numpy as np
import torch

try:  # onnxruntime is optional: without it only the OpenVINO IR (--ir) is checked
    import onnxruntime as ort
except ImportError:
    ort = None

from model_neu import IMG_SIZE, Net
from neu_preprocess import CLASSES
from train_neu import load_split

ap = argparse.ArgumentParser()
ap.add_argument("--onnx", default="Defect-classifier.onnx")
ap.add_argument("--weights", default="model.pth")
ap.add_argument("--ir", default=None, help="OpenVINO IR .xml to compare as well")
ap.add_argument("--data", default="data")
args = ap.parse_args()

model = Net()
model.load_state_dict(torch.load(args.weights, map_location="cpu"))
model.eval()

runners = {}
if ort is not None:
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    runners["onnxruntime"] = lambda x: sess.run(None, {in_name: x})[0]
else:
    print("onnxruntime not installed -> skipping the ONNX Runtime check (pip install onnxruntime to enable)")
if args.ir:
    compiled = ov.Core().compile_model(args.ir, "CPU")
    runners["openvino_ir"] = lambda x: compiled(x)[compiled.output(0)]

# ---- 1. whole test set -------------------------------------------------------
xte, yte = load_split("test")
with torch.no_grad():
    ref = torch.cat([model(xte[i:i + 64]) for i in range(0, len(xte), 64)]).numpy()
print(f"PyTorch test accuracy: {(ref.argmax(1) == yte.numpy()).mean():.4f} ({len(yte)} images)")
for name, run in runners.items():
    out = np.concatenate([run(xte[i:i + 1].numpy()) for i in range(len(xte))])
    print(f"{name:12s} max|diff| vs PyTorch = {np.abs(out - ref).max():.2e}, "
          f"same prediction on {(out.argmax(1) == ref.argmax(1)).mean() * 100:.1f}% of images, "
          f"accuracy {(out.argmax(1) == yte.numpy()).mean():.4f}")

# ---- 2. reference outputs for the FP16 sample inputs -------------------------
with open(os.path.join(args.data, "samples.json")) as f:
    samples = json.load(f)
refs = {}
for stem, info in sorted(samples.items()):
    x = np.fromfile(os.path.join(args.data, stem + ".bin"), dtype=np.float16)
    assert x.size == IMG_SIZE * IMG_SIZE, f"{stem}.bin has {x.size} values"
    x = x.astype(np.float32).reshape(1, 1, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        p = model(torch.from_numpy(x))[0].numpy()
    refs[stem] = {"true": info["class_name"], "pred": CLASSES[int(p.argmax())],
                  "probabilities": [round(float(v), 6) for v in p]}
    print(f"{stem:22s} true={info['class_name']:16s} pred={CLASSES[int(p.argmax())]:16s} p={p.max():.3f}")
with open(os.path.join(args.data, "reference_outputs.json"), "w") as f:
    json.dump({"classes": CLASSES, "samples": refs}, f, indent=1)
ok = sum(r["true"] == r["pred"] for r in refs.values())
print(f"samples correct: {ok}/{len(refs)}  -> {args.data}/reference_outputs.json")
