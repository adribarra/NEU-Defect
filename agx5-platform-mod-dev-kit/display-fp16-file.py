"""Show a 64x64 FP16 input file as a small ASCII picture (to check what is sent to the FPGA).

Usage: python display-fp16-file.py input.bin
Prints 64 columns x 32 rows (two image rows are averaged into one text row);
darker text = darker pixel.
"""
import sys

import numpy as np

SIDE = 64
RAMP = " .:-=+*#%@"  # dark -> bright


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    data = np.fromfile(sys.argv[1], dtype=np.float16).astype(np.float32)
    if data.size != SIDE * SIDE:
        print(f"Expected {SIDE * SIDE} values, found {data.size}")
        sys.exit(2)
    img = data.reshape(SIDE, SIDE)
    lo, hi = float(img.min()), float(img.max())
    scaled = (img - lo) / max(hi - lo, 1e-6)
    rows = (scaled[0::2] + scaled[1::2]) / 2
    print()
    for r in rows:
        print("".join(RAMP[min(int(v * len(RAMP)), len(RAMP) - 1)] for v in r))
    print(f"\nvalue range: [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main()
