#!/bin/bash
# Rebuild everything needed for the Quartus compile in a fresh WSL environment
# (after re-cloning the project): OpenVINO IR from the committed ONNX, then parameter ROM + IP.
#
# Usage, in the cloned project folder inside WSL:
#   ./resume_hw.sh /mnt/c/NEU-Defect/build-agx5-neu/hw     # also copy the IP into the Quartus project
#   ./resume_hw.sh                                          # only generate it locally

# Save the argument BEFORE sourcing: the setupvars scripts overwrite the positional parameters ($@).
DEST="${1:-}"

source ~/build-openvino-dev/openvino_env/bin/activate
source /opt/intel/openvino_2024.6.0/setupvars.sh
source /opt/altera/fpga_ai_suite_2025.1.1/dla/setupvars.sh

# (set -e only after the setupvars scripts, they may return non-zero codes)
set -e
set -o pipefail

# Defect-classifier.xml/.bin are not committed: regenerate them from Defect-classifier.onnx
if [ ! -f Defect-classifier.xml ]; then
  ovc Defect-classifier.onnx --compress_to_fp16 False
fi

if [ -n "$DEST" ]; then
  ./gen_ip.sh "$DEST" 2>&1 | tee gen_ip.log
else
  ./gen_ip.sh 2>&1 | tee gen_ip.log
fi
