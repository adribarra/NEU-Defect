#!/bin/bash
# Run FP16 input files through the FPGA AI Suite software emulation, one at a time, using the
# streaming input pipe (same flow as Arrow lab section 11, automated).
#
# Usage (from the project folder, after: source dla_init_local_directory.sh and building the runtime):
#   ./run_emulation.sh data/crazing_241.bin                  # a single sample
#   ./run_emulation.sh data/*.bin                            # the 18 samples
#   ./run_emulation.sh -o emu_results_test data_test/*.bin   # full test set (360 images)
# Re-running skips inputs that already have a result in <outdir> (FORCE=1 to redo them all).
# Output: <outdir>/<name>.txt (result.txt of each run) and <outdir>/<name>.log (console output)

set -u
OUT=emu_results
if [ "${1:-}" = "-o" ]; then OUT=$2; shift 2; fi
[ $# -gt 0 ] || { echo "usage: $0 [-o outdir] file1.bin [file2.bin ...]"; exit 1; }
: "${COREDLA_WORK:?COREDLA_WORK is not set: run 'source dla_init_local_directory.sh' in the project folder}"

BENCH=$COREDLA_WORK/runtime/build_Release/dla_benchmark/dla_benchmark
[ -x "$BENCH" ] || { echo "Not found: $BENCH  (build it: cd \$COREDLA_WORK/runtime && ./build_runtime.sh -target_emulation)"; exit 1; }

PROJ=$(pwd)
ARCH=$PROJ/AGX5_Streaming_Ddrfree_Softmax.arch
NET=$PROJ/Defect-classifier.xml
mkdir -p "$PROJ/$OUT" "$PROJ/emu_work"
cd "$PROJ/emu_work" || exit 1

n=0; ok=0
for f in "$@"; do
  n=$((n+1))
  stem=$(basename "$f" .bin)
  case "$f" in /*) src=$f ;; *) src=$PROJ/$f ;; esac
  # resumable: skip inputs that already have a result (use a new -o folder or FORCE=1 to redo)
  if [ -s "$PROJ/$OUT/$stem.txt" ] && [ "${FORCE:-0}" != "1" ]; then
    ok=$((ok+1)); echo "[$n/$#] $stem: already done, skipped"; continue
  fi
  rm -f pipe result.txt

  "$BENCH" -b 1 -niter 1 -nireq 1 -m "$NET" -d HETERO:FPGA \
    -streaming_input_pipe pipe -arch_file "$ARCH" -dump_output \
    -folding_option 0 -plugins emulation > "$PROJ/$OUT/$stem.log" 2>&1 &
  pid=$!

  # wait until dla_benchmark has created the pipe (or died)
  for i in $(seq 1 600); do
    [ -p pipe ] && break
    kill -0 $pid 2>/dev/null || break
    sleep 0.2
  done
  if [ ! -p pipe ]; then
    echo "[$n/$#] $stem: pipe was not created, see $OUT/$stem.log"
    wait $pid 2>/dev/null
    continue
  fi

  timeout 300 cat "$src" > pipe
  wait $pid
  if [ -s result.txt ]; then
    cp result.txt "$PROJ/$OUT/$stem.txt"
    ok=$((ok+1))
    echo "[$n/$#] $stem: ok"
  else
    echo "[$n/$#] $stem: no result.txt, see $OUT/$stem.log"
  fi
done
echo "Done: $ok/$n runs produced a result in $OUT/"
