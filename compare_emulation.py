"""Compare FPGA AI Suite emulation (or board) results with the PyTorch reference.

Usage:
  python compare_emulation.py                                   # data/reference_outputs.json vs emu_results/
  python compare_emulation.py --reference data_test/reference_outputs.json --results emu_results_test

For every <name>.txt in the results folder, the 6 class probabilities are read (comments after '#' ignored),
and compared with the reference for <name>. Reports:
  - accuracy of the emulation vs the true labels, and of PyTorch (FP32) vs the true labels
  - how often emulation and PyTorch predict the same class
  - the largest probability difference (effect of FP11 quantization)
Only needs numpy-free standard Python.
"""
import argparse
import glob
import json
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("--reference", default="data/reference_outputs.json")
ap.add_argument("--results", default="emu_results")
ap.add_argument("--show", type=int, default=30, help="max per-sample lines to print")
args = ap.parse_args()

ref = json.load(open(args.reference))
classes, samples = ref["classes"], ref["samples"]
NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")

rows, bad, warned = [], [], False
for path in sorted(glob.glob(os.path.join(args.results, "*.txt"))):
    stem = os.path.splitext(os.path.basename(path))[0]
    if stem not in samples:
        continue
    text = open(path).read()
    # result.txt lines look like "0.500000 # Layout: [N,C]; Index: 0 3": keep only the value before '#'
    body = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    vals = [float(v) for v in NUM.findall(body)]
    if len(vals) < len(classes):
        bad.append((stem, text.strip()[:200]))
        continue
    if len(vals) > len(classes) and not warned:
        print(f"NOTE: {stem}.txt has {len(vals)} numbers, using the first {len(classes)}. "
              f"Check the file format if results look wrong.")
        warned = True
    p = vals[:len(classes)]
    r = samples[stem]
    emu_pred = classes[max(range(len(p)), key=p.__getitem__)]
    diff = max(abs(a - b) for a, b in zip(p, r["probabilities"]))
    rows.append((stem, r["true"], r["pred"], emu_pred, diff, sum(p)))

for stem, text in bad:
    print(f"UNREADABLE {stem}.txt: {text!r}")
if not rows:
    raise SystemExit("No usable results found.")

print(f"{'sample':24s} {'true':16s} {'pytorch':16s} {'emulation':16s} max|dp|  sum(p)")
for stem, t, rp, ep, d, s in rows[:args.show]:
    flag = "" if rp == ep else "   <-- differs"
    print(f"{stem:24s} {t:16s} {rp:16s} {ep:16s} {d:.4f}  {s:.3f}{flag}")
if len(rows) > args.show:
    print(f"... ({len(rows) - args.show} more)")

n = len(rows)
print("\n=== Summary ===")
print(f"samples compared          : {n}  (unreadable: {len(bad)})")
print(f"PyTorch FP32 accuracy     : {sum(r[1] == r[2] for r in rows) / n:.4f}")
print(f"Emulation (FP11) accuracy : {sum(r[1] == r[3] for r in rows) / n:.4f}")
print(f"Same class as PyTorch     : {sum(r[2] == r[3] for r in rows) / n:.4f}")
print(f"Max prob. difference      : {max(r[4] for r in rows):.4f}   mean: {sum(r[4] for r in rows) / n:.4f}")
