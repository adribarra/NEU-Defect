# NEU surface-defect classifier on the AXC3000 (FPGA AI Suite)

A CNN that classifies steel-surface defects (NEU-CLS, 6 classes) running on the Agilex 3 FPGA of the
Arrow AXC3000 board with the Altera FPGA AI Suite. It follows the structure of Arrow's
[`FPGA_AI_Suite_lab`](https://github.com/ArrowElectronics/altera_workshops/tree/main/axc3000/FPGA_AI_Suite_lab)
(MNIST digits), replacing MNIST with NEU surface defects.

| Class index | Defect |
|---|---|
| 0 | crazing |
| 1 | inclusion |
| 2 | patches |
| 3 | pitted_surface |
| 4 | rolled-in_scale |
| 5 | scratches |

## Results

| Stage | Result |
|---|---|
| PyTorch FP32, 360 held-out test images | **97.78%** (352/360) |
| OpenVINO IR vs PyTorch | same class on 100% of the test images, max probability difference 4.8e-7 |
| Software emulation of the FPGA IP (FP11 arithmetic), same 360 images | **97.50%** (351/360), same class as PyTorch on 99.72%, mean probability difference 0.0078 |
| Board (AXC3000), 18 sample images | identical per-sample numbers to the emulation; 17/18 same class as PyTorch |
| `dla_compiler` throughput estimate | 524 fps at the 350 MHz target (an estimate, not measured on the board) |
| Quartus fit, `A3CY100BM16AE7S` | 10,666 / 34,000 ALMs (31%), 161 / 262 RAM blocks (61%), 16 / 138 DSPs (12%) |
| Quartus timing | all checks met; worst setup slack +3.707 ns, worst hold slack +0.006 ns |

The hardest pair of classes is inclusion vs pitted_surface. The only sample on which the board
(and the emulation) disagrees with PyTorch is `inclusion_243`, which PyTorch itself classifies with
only 51% confidence. Raw records are in [`results/`](results). The full 360-image test set was run
through the emulation, **not** through the board.

Training results vary by a few tenths of a percent from run to run, even with a fixed seed
(multithreaded CPU math is not bit-reproducible). The committed `model.pth` is the one used for every
number above.

## Flow

```mermaid
flowchart LR
    ds[NEU-CLS dataset] --> prep[prepare_dataset.py]
    prep --> train[Training notebook / train_neu.py]
    train --> onnx[convert-pt-2-onnx.py]
    onnx --> ovc[ovc: OpenVINO IR]
    ovc --> dlc[dla_compiler: size the arch]
    dlc --> emu[Emulation: run_emulation.sh]
    ovc --> gen[gen_ip.sh: dlac + dla_create_ip]
    gen --> q[Quartus compile: top.sof]
    q --> board[AXC3000 board: demo.bat]
```

## Repository layout

| Path | Purpose |
|---|---|
| `neu_preprocess.py` | Shared preprocessing (grayscale, resize to 64x64, normalize, FP16). Used by every stage. |
| `prepare_dataset.py` | Builds train/val/test splits, normalization stats, 18 sample inputs in `data/`. |
| `model_neu.py`, `train_neu.py`, `PyTorch-NEU-Defect.ipynb` | Model and training (the notebook is Colab-friendly). |
| `convert-pt-2-onnx.py`, `print-summary.py`, `verify_onnx.py` | ONNX export, model summary, ONNX/OpenVINO vs PyTorch check. |
| `AGX5_Streaming_Ddrfree_Softmax.arch` | The tuned FPGA AI Suite architecture (see below). Keep this file name. |
| `run_emulation.sh`, `compare_emulation.py`, `export_test_bins.py` | Emulation of the IP with the streaming pipe, comparison with PyTorch, export of all 360 test inputs to `data_test/`. |
| `gen_ip.sh`, `update-bitstream.sh` | Parameter ROM + IP generation (`gen_ip.sh`), and the all-in-one flow including the Quartus compile (`update-bitstream.sh`, only for a machine that has both the FPGA AI Suite and Quartus). |
| `build-agx5-neu/hw/` | Quartus project (from Arrow). The generated `coredla_ip/` is copied in here and is not committed. |
| `agx5-platform-mod-dev-kit/` | Board demo: image to FP16, System Console script, post-processing, `run_board_samples.py`. |
| `data/`, `data_test/`, `prepared/` | 18 samples, all 360 test inputs, the prepared arrays and `norm.json`. |
| `dataset/` | NEU-CLS images (`train/`, `validation/`). |
| `lab_commands.txt` | Copy-and-paste command list for the whole flow. |
| `results/` | Quartus summaries, the first board demo, and the 18-sample board run. |

## Requirements

- Host (any OS): Python 3 with `pip install -r requirements.txt`.
- Linux or WSL (Ubuntu 22.04): OpenVINO 2024.6.0, Altera FPGA AI Suite 2025.1.1 (with a license for
  `dla_create_ip --licensed`).
- Windows: Quartus Prime Pro 25.1.1 (Quartus and System Console), a Python with `numpy` and `pillow`.
- The AXC3000 board connected over USB (JTAG).

## Step by step

All commands in one place: [`lab_commands.txt`](lab_commands.txt).

1. **Dataset.** Put NEU-CLS in `dataset/{train,validation}/images/<class>/`, then
   `python prepare_dataset.py`. The provided `validation` folder is used as the held-out **test** set
   (60 per class); 40 images per class are taken from `train` as the validation set, so the split is
   1200 train / 240 val / 360 test. Mean/std come from the training set only (`prepared/norm.json`).
2. **Train.** Run `PyTorch-NEU-Defect.ipynb` or `python train_neu.py` (80 epochs, Adam, cosine LR,
   flip/shift/gain augmentation, best validation checkpoint saved to `model.pth`).
3. **Export.** `python convert-pt-2-onnx.py` writes `Defect-classifier.onnx`; in the OpenVINO
   environment run `ovc Defect-classifier.onnx --compress_to_fp16 False`, then
   `python verify_onnx.py --ir Defect-classifier.xml`.
4. **Size the architecture.** `dla_compiler` with the streaming arch (commands in `lab_commands.txt`).
5. **Emulate.** `source dla_init_local_directory.sh`, build the runtime once
   (`./build_runtime.sh -target_emulation`), then
   `./run_emulation.sh data/*.bin && python compare_emulation.py`. Running all 360 test images
   (`-o emu_results_test data_test/*.bin`) takes about an hour (about 10 s per image).
6. **Generate the IP.** `./gen_ip.sh <path to build-agx5-neu/hw>`. It needs `Defect-classifier.xml/.bin`,
   which are not committed: after a fresh clone run the `ovc` command of step 3 first.
7. **Compile in Quartus Pro.** Open `build-agx5-neu/hw/top.qpf` (or `quartus_sh --flow compile top`).
8. **Program and run the board.** Program `output_files/top.sof`, then in
   `agx5-platform-mod-dev-kit`: `demo.bat ..\data\crazing_241.bmp` or `python run_board_samples.py`.

## Model

Three conv layers (3x3, no padding) with ReLU and 2x2 max-pool, then FC 2304 to 64 and FC 64 to 6 with
softmax: 171,206 parameters, input 1x64x64. It uses only operations the AGX5 streaming architecture
supports (no BatchNorm, no padding, dropout only during training). A smaller variant
(`Net(base=8, fc_hidden=32)`, 43k parameters) reached only about 92% in the same setup and is kept as a
fallback in case a smaller device or arch is needed.

Input: the 200x200 images are resized to 64x64 (the Arrow arch was sized for 28x28), then normalized and
stored as FP16 (8192 bytes).

## Architecture changes vs Arrow's MNIST arch

| Parameter | Arrow (28x28) | NEU (64x64) | How it was found |
|---|---|---|---|
| `stream_buffer_depth` | 2048 | 12288 | 4096: width-concat error; 8192: height-concat error; 12288 and 16384 compile (estimated 207 and 215 M20Ks) |
| `filter_scratchpad.filter_depth` | 1532 | 10726 | exact value reported by `dla_compiler` |
| `filter_scratchpad.bias_scale_depth` | 26 | 48 | exact value reported by `dla_compiler` |
| `config_network.config_cache_depth` | 641 | 641 | reported 769 while the image was sliced; 641 once the buffer was large enough |

A back-of-the-envelope formula matched the compiler: per layer, `ceil(K/k_vector) * ceil(C/c_vector) * H * W`
for the filters (fully connected layers count as convolutions over the whole feature map) and
`ceil(K/k_vector)` for the biases. It predicted 1529 for Arrow's LeNet (the arch has 1532), and 10724
for ours (the compiler asked for 10726).

The arch file name must stay `AGX5_Streaming_Ddrfree_Softmax.arch`: `dla_platform.qsf` refers to the
generated IP folder `AGX5_Streaming_Ddrfree_Softmax_AGX5`.

## Things that went wrong, and what to remember

- **Stream buffer sizing.** Errors such as "Width concats not supported in DDR-free architectures" mean
  the feature maps do not fit in the stream buffer without slicing. Changing
  `output_image_width_max` did not help. Raise `stream_buffer_depth` instead.
- **Input larger than the ingress memory.** The board design has a 4096-byte input memory (sized for
  28x28). The 8192-byte input is split into two chunks by `system_console_lib.tcl`, which worked
  without changing the hardware.
- **`import openvino` must come first.** The CoreDLA `openvino` module fails with "Another python module
  imported before openvino loaded libstdc++" otherwise; `verify_onnx.py` imports it before anything else.
- **`setupvars.sh` overwrites `$@`.** Sourcing the FPGA AI Suite and OpenVINO environment scripts inside
  a shell script replaces its arguments (the destination folder given to `gen_ip.sh` came out as an
  error message once). Source the environment in your shell, not inside the script, or save the
  arguments first.
- **`dla_create_ip --licensed`** prints "Overriding license check"; the Quartus compile still succeeded.
- **Quartus project trimmed.** Arrow's Agilex 7 build-flow files (`generate_sof.tcl`, PLL-adjust and report
  scripts, `.build.json`, `board.qsys.legacy`, ...) were removed from `build-agx5-neu/hw/` after checking
  that nothing in the project referenced them. The compile that produced the results above was done
  before this removal, so run one Quartus compile on your copy to confirm.
- **Hold slack** is positive but small (+0.006 ns and +0.015 ns on two clocks). Timing was met, but
  compare new compiles against these numbers.

## Not done / ideas

- The 360-image test set has not been run on the board; the emulation reproduced the board numbers
  exactly on the 18 samples.
- Throughput and latency on the board were not measured (`system_console_script.tcl` has
  `--system_performance` and `--core_ip_performance` modes for that).
- Possible accuracy work on inclusion vs pitted_surface: more augmentation, larger input, or
  quantization-aware training.

## Credits

- Lab structure and platform files: Arrow Electronics,
  [altera_workshops/axc3000/FPGA_AI_Suite_lab](https://github.com/ArrowElectronics/altera_workshops/tree/main/axc3000/FPGA_AI_Suite_lab).
- NEU surface defect database (Northeastern University): K. Song and Y. Yan, "A noise robust method
  based on completed local binary patterns for hot-rolled steel strip surface defects", Applied Surface
  Science, 2013.
