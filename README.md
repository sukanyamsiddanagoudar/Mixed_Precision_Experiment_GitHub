# Mixed Precision Model Training — Experiment 7

This repository documents a CIFAR-10 CNN training experiment comparing standard FP32 training with CUDA Automatic Mixed Precision (AMP).

## Aim
Train the same small convolutional neural network using FP32 and AMP, compare accuracy, training time and peak allocated GPU memory, and investigate batch-size effects.

## Environment used

| Item | Recorded value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU memory | 15.9 GB |
| Compute capability | 12.0 |
| Tensor Cores | Yes |
| Python | 3.11.9 |
| PyTorch | 2.15.0+cu132 |
| PyTorch CUDA runtime | 13.2 |
| Dataset | CIFAR-10 |

`nvidia-smi` displayed CUDA UMD Version 13.3. PyTorch separately reported CUDA runtime 13.2.

## Repository contents

- `lab_common.py` — CIFAR-10 loading, CNN definition, training, evaluation and CSV saving.
- `step2_fp32.py` — FP32 baseline at batch size 128.
- `step3_amp.py` — AMP baseline at batch size 128.
- `step4_batch_sweep.py` — FP32 and AMP runs at batch sizes 32, 64, 128, 256, 512, 1024, 2048 and 4096.
- `step5_comparison.py` — generates the three-panel comparison graph.
- `results.csv` — all 18 recorded experiment runs.
- `comparison.png` — comparison graph.
- `results/RESULTS.md` — tables, observations, discussion and conclusion.
- `screenshots/` — intentionally left empty for screenshots to be added manually.
- `data/` — placeholder; CIFAR-10 downloads here when scripts are run.

## Setup

Create and activate a Python virtual environment, then install dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build compatible with your NVIDIA driver if required. Verify CUDA:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

## Running

```bash
python lab_common.py
python step2_fp32.py
python step3_amp.py
python step4_batch_sweep.py
python step5_comparison.py
```

**Warning:** The training scripts really train the network and append results to `results.csv`. The full batch sweep can take a long time, especially FP32 at large batch sizes. Do not rerun the sweep just to view the saved results. The CSV and graph already contain the recorded outputs.

## Main findings

- Baseline batch size 128: FP32 accuracy 66.14%; AMP accuracy 67.91%.
- Baseline average epoch time: FP32 5.76 s; AMP 3.60 s.
- Baseline peak allocated GPU memory: FP32 4894 MB; AMP 2095 MB.
- Highest observed sweep accuracy: AMP 75.94% at batch size 32.
- Both modes completed batch size 4096 without OOM.
- Batch size 8192 was started but manually stopped. It has no completed result and no OOM result.
- 4096 is the largest tested and completed batch size, not a proven maximum hardware capacity.

## Interpretation notes

The standalone baseline runs and batch-128 sweep runs are separate runs; both are preserved in the CSV. The graph retains the later sweep record for duplicate mode/batch-size pairs. Peak memory is PyTorch's `torch.cuda.max_memory_allocated()` measurement, not total GPU board memory. Runtime and accuracy can vary on reruns due to software, machine load and other conditions.

## GitHub preparation

Add your own screenshots to `screenshots/`, then initialize and push this folder as a Git repository. Review the contents before publishing and do not include unrelated personal files.
