@echo off
REM NEU defect demo: image -> FP16 -> FPGA inference via System Console -> class probabilities
REM Usage: demo.bat [image.bmp]      (default: ..\data\crazing_241.bmp)
set IMG=%1
if "%IMG%"=="" set IMG=..\data\crazing_241.bmp

echo.
echo *** Convert the image (%IMG%) to the 64x64 FP16 binary format ***
echo.
python convert_bmp_2_bin_fp16.py %IMG% input.bin

echo.
echo *** Display image ***
echo.
python display-fp16-file.py input.bin

echo.
echo *** Run inference on FPGA using system console ***
echo.
system-console.exe --script=system_console_script.tcl --input input.bin --num_inferences 1 --output_shape [6 1 1] --functional --arch ../AGX5_Streaming_Ddrfree_Softmax.arch

echo.
echo *** Post process inference results ***
echo.
python streaming_post_processing.py output1.bin

echo.
echo *** Display inference results ***
echo.
python show_prediction.py output_pp.bin
