"""Show the FPGA result as class probabilities.

Run after streaming_post_processing.py (which writes output_pp.bin).
Usage: python show_prediction.py [output_pp.bin]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from neu_preprocess import CLASSES  # noqa: E402


def read_probabilities(path):
    vals = np.fromfile(path, dtype=np.float16).astype(np.float32)
    return vals


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "output_pp.bin"
    vals = read_probabilities(path)
    if len(vals) < len(CLASSES):
        print(f"Only {len(vals)} values in {path}, expected {len(CLASSES)}: {vals}")
        sys.exit(2)
    if len(vals) > len(CLASSES):
        print(f"NOTE: {len(vals)} values found, using the first {len(CLASSES)}: all = {vals}")
    p = vals[:len(CLASSES)]
    best = int(p.argmax())
    print(f"{'class':18s} probability")
    for i, c in enumerate(CLASSES):
        print(f"{c:18s} {p[i]:8.4f} {'<-- predicted' if i == best else ''}")
    print(f"sum of probabilities = {p.sum():.3f} (should be close to 1)")
    print(f"\nPREDICTION: {CLASSES[best]}")


if __name__ == "__main__":
    main()
