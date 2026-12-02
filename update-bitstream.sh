#!/bin/bash
# Full flow on a machine that has both the FPGA AI Suite and Quartus Pro in the PATH:
# regenerate parameter ROM + IP, compile the Quartus project, copy top.sof.
# (If Quartus runs on another machine, use ./gen_ip.sh <quartus-project-folder> and compile there.)
set -x

./gen_ip.sh || exit 1

# compile project
pushd .
cd ./build-agx5-neu/hw
cp -r ../coredla_ip ./coredla_ip
quartus_sh --flow compile top
cp output_files/top.sof ../
popd

set +x
