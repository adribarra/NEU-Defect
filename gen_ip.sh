#!/bin/bash
# Step 7a: generate the parameter ROM (dlac) and the CoreDLA IP (dla_create_ip) for the NEU model.
# Same commands as Arrow lab sections 12.1 and 12.2 (+13.1 copy), in one script.
#
# Usage (run in the project folder, with the OpenVINO + FPGA AI Suite environment sourced):
#   ./gen_ip.sh                          # generate into ./build-agx5-neu/coredla_ip
#   ./gen_ip.sh /mnt/c/path/to/NEU_defect/build-agx5-neu/hw
#                                        # ...and also copy the IP into that Quartus project folder
# The arch file name must stay AGX5_Streaming_Ddrfree_Softmax.arch: dla_platform.qsf refers to
# the generated IP folder AGX5_Streaming_Ddrfree_Softmax_AGX5.
set -ex

ARCH=./AGX5_Streaming_Ddrfree_Softmax.arch
NET=./Defect-classifier.xml

rm -rf ./build-agx5-neu/coredla_ip ./build-agx5-neu/hw/coredla_ip ./dlac-out

# 1. compile the network for the streaming arch -> parameter ROM (.mif files) in dlac-out/parameter_rom
#    (remove --ffolding-option 0 if using FPGA AI Suite 2025.1; it is needed for 2025.1.1)
dlac \
--network-file $NET \
--march $ARCH \
--foutput-format=open_vino_hetero \
--o defect_classifier-bin.bin \
--fplugin HETERO:FPGA \
--dumpdir ./dlac-out/ \
--ffolding-option 0 \
--fanalyze-performance --fanalyze-area

# 2. generate the IP with the parameter ROM baked in
dla_create_ip \
--flow create_ip \
--arch $ARCH \
--ip_dir ./build-agx5-neu/coredla_ip \
--parameter_rom_dir ./dlac-out/parameter_rom/ --licensed

ls ./build-agx5-neu/coredla_ip
ls ./build-agx5-neu/coredla_ip/altera_ai_ip/verilog/ | head

# 3. optional: copy the IP into the Quartus project folder (e.g. on the Windows side)
if [ $# -ge 1 ]; then
  if [ ! -d "$1" ]; then
    echo "ERROR: destination folder '$1' does not exist; IP was generated in ./build-agx5-neu/coredla_ip but not copied." >&2
    exit 1
  fi
  rm -rf "$1/coredla_ip"
  cp -R ./build-agx5-neu/coredla_ip "$1/"
  echo "Copied IP to $1/coredla_ip"
fi
