"""Run the sample inputs on the FPGA board (one System Console session per sample) and compare
the board results with the PyTorch reference (data/reference_outputs.json).

Run from this folder (agx5-platform-mod-dev-kit) with the board programmed (top.sof loaded):
  python run_board_samples.py                        # the 18 samples in ../data
  python run_board_samples.py ../data/crazing_241.bin ../data/scratches_241.bin
  python run_board_samples.py --syscon "C:/altera_pro/25.1.1/syscon/bin/system-console.exe"
  python run_board_samples.py --reference ../data_test/reference_outputs.json ../data_test/*.bin
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from neu_preprocess import CLASSES  # noqa: E402
from streaming_post_processing import process_file  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("inputs", nargs="*", help="FP16 .bin inputs (default: ../data/*.bin)")
ap.add_argument("--syscon", default="system-console", help="System Console executable")
ap.add_argument("--arch", default="../AGX5_Streaming_Ddrfree_Softmax.arch")
ap.add_argument("--reference", default=os.path.join(HERE, "..", "data", "reference_outputs.json"))
ap.add_argument("--out", default="board_results", help="folder for raw outputs and logs")
args = ap.parse_args()

# Work with absolute paths (System Console runs with this folder as its working directory).
# Forward slashes are used so Tcl is happy on Windows too.
absp = lambda p: os.path.abspath(p).replace("\\", "/")
if os.path.exists(args.syscon):  # a path to the executable, not a name found on PATH
    args.syscon = absp(args.syscon)
inputs = [absp(p) for p in (args.inputs or sorted(glob.glob(os.path.join(HERE, "..", "data", "*.bin"))))]
ref = json.load(open(absp(args.reference)))["samples"]
args.out = absp(args.out)
os.makedirs(args.out, exist_ok=True)

rows = []
for path in inputs:
    stem = os.path.splitext(os.path.basename(path))[0]
    cmd = [args.syscon, "--script=system_console_script.tcl", "--input", path,
           "--num_inferences", "1", "--output_shape", "[6 1 1]", "--functional", "--arch", args.arch]
    out1 = os.path.join(HERE, "output1.bin")
    if os.path.exists(out1):
        os.remove(out1)
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    with open(os.path.join(args.out, stem + ".log"), "w") as f:
        f.write(res.stdout + "\n" + res.stderr)
    if not os.path.exists(out1):
        print(f"{stem:24s} FAILED (no output1.bin) - see {args.out}/{stem}.log")
        continue
    os.replace(out1, os.path.join(args.out, stem + "_raw.bin"))
    pp = os.path.join(args.out, stem + "_pp.bin")
    process_file(os.path.join(args.out, stem + "_raw.bin"), pp)
    vals = np.fromfile(pp, dtype=np.float16).astype(np.float32)
    if len(vals) < len(CLASSES):
        print(f"{stem:24s} FAILED: only {len(vals)} values after post-processing")
        continue
    p = vals[:len(CLASSES)]
    pred = CLASSES[int(p.argmax())]
    r = ref.get(stem)
    if r:
        diff = float(np.abs(p - np.array(r["probabilities"])).max())
        rows.append((stem, r["true"], r["pred"], pred, diff, float(p.sum())))
        flag = "" if pred == r["pred"] else "   <-- differs from PyTorch"
        print(f"{stem:24s} true={r['true']:16s} pytorch={r['pred']:16s} board={pred:16s} "
              f"max|dp|={diff:.4f}{flag}")
    else:
        print(f"{stem:24s} board={pred}  p={np.round(p, 4).tolist()}")

if rows:
    n = len(rows)
    print("\n=== Summary ===")
    print(f"samples compared      : {n}")
    print(f"PyTorch FP32 accuracy : {sum(r[1] == r[2] for r in rows) / n:.4f}")
    print(f"Board accuracy        : {sum(r[1] == r[3] for r in rows) / n:.4f}")
    print(f"Same class as PyTorch : {sum(r[2] == r[3] for r in rows) / n:.4f}")
    print(f"Max prob. difference  : {max(r[4] for r in rows):.4f}   mean: {sum(r[4] for r in rows) / n:.4f}")
