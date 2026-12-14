#!/usr/bin/env python3
"""NEU defect image (BMP/JPG/PNG, any size) -> 64x64 FP16 input file for the FPGA.

Uses the SAME preprocessing as training and emulation (neu_preprocess.py in the project root):
grayscale -> resize to 64x64 -> /255 -> (x - mean) / std -> float16, 64*64*2 = 8192 bytes.
The mean/std come from ../prepared/norm.json (written by prepare_dataset.py).

Usage:
  python convert_bmp_2_bin_fp16.py input.bmp output.bin
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from neu_preprocess import IMG_SIZE, image_to_fp16_bin  # noqa: E402


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    src, dst = sys.argv[1], sys.argv[2]
    try:
        arr = image_to_fp16_bin(src, dst)
    except Exception as e:  # noqa: BLE001
        print(f"Conversion failed: {e}", file=sys.stderr)
        sys.exit(2)
    print(f"{src} -> {dst}: {IMG_SIZE}x{IMG_SIZE} FP16, {arr.size * 2} bytes, "
          f"range [{float(arr.min()):.3f}, {float(arr.max()):.3f}]")


if __name__ == "__main__":
    main()
