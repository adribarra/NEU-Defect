#!/bin/bash
# Try several stream_buffer_depth values and print the key lines of each dla_compiler run.
# Usage: ./try_stream_depths.sh 8192 16384 32768     (run in the folder with the .arch and the .xml)
ARCH=AGX5_Streaming_Ddrfree_Softmax.arch
NET=Defect-classifier.xml
for d in "$@"; do
  echo "=================== stream_buffer_depth = $d ==================="
  sed "s/^stream_buffer_depth *:.*/stream_buffer_depth : $d/" $ARCH > try_$d.arch
  dla_compiler --march ./try_$d.arch --network-file ./$NET \
    --foutput-format=open_vino_hetero --o try_$d-bin.bin --fplugin=HETERO:FPGA \
    --fanalyze-performance --fanalyze-area --ffolding-option 0 --dumpdir work_try_$d \
    > try_$d.log 2>&1
  grep -E "Error Description|FINAL THROUGHPUT =|ALMs|DSPs|M20Ks|^\(" try_$d.log | head -12
done
