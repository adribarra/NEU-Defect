"""Export the trained NEU defect model (model.pth) to ONNX for OpenVINO / FPGA AI Suite.

Usage: python convert-pt-2-onnx.py [--weights model.pth] [--out Defect-classifier.onnx]
Then:  ovc Defect-classifier.onnx --compress_to_fp16 False
"""
import argparse

import torch

from model_neu import IMG_SIZE, Net

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="model.pth")
ap.add_argument("--out", default="Defect-classifier.onnx")
ap.add_argument("--base", type=int, default=16)
ap.add_argument("--fc-hidden", type=int, default=64)
args = ap.parse_args()

# Step 1: build the network and load the trained weights
model = Net(base=args.base, fc_hidden=args.fc_hidden)
model.load_state_dict(torch.load(args.weights, map_location="cpu"))
model.eval()  # dropout off; the exported graph is conv/relu/pool/fc/softmax only

# Step 2: dummy input (batch=1, channels=1, height=64, width=64)
dummy_input = torch.randn(1, 1, IMG_SIZE, IMG_SIZE)

# Step 3: export. Fixed shapes (no dynamic axes) because the FPGA IP is built for one size.
torch.onnx.export(model, dummy_input, args.out, opset_version=13,
                  input_names=["input"], output_names=["probabilities"])

# Step 4: summary
try:
    from torchinfo import summary
    summary(model, input_size=(1, 1, IMG_SIZE, IMG_SIZE))
except ImportError:
    print(model)
print(f"Input shape: {tuple(dummy_input.shape)}")
print(f"Output shape: {tuple(model(dummy_input).shape)}")
print(f"Exported {args.out}")
