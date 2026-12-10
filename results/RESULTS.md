# Experiment Results and Analysis

## Table 1 — System details

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU memory | 15.9 GB |
| Compute capability | 12.0 |
| Tensor Cores | Yes |
| Python | 3.11.9 |
| PyTorch | 2.15.0+cu132 |
| PyTorch CUDA runtime | 13.2 |
| Dataset | CIFAR-10 |

## Table 2 — FP32 vs AMP baseline (batch size 128)

| Metric | FP32 | AMP | Difference |
|---|---:|---:|---:|
| Average epoch time | 5.76 s | 3.60 s | AMP 37.5% lower |
| Total training time | 31.70 s | 20.57 s | AMP 35.1% lower |
| Final test accuracy | 66.14% | 67.91% | AMP +1.77 percentage points |
| Peak allocated GPU memory | 4894 MB | 2095 MB | AMP 57.2% lower |
| Speed-up (average epoch time) | 1.00× | 1.60× | 1.60× |

## Table 3 — Batch-size sweep results

| Batch size | Precision | Accuracy | Avg. epoch time | Total time | Peak memory |
|---:|---|---:|---:|---:|---:|
| 32 | AMP | 75.94% | 6.18 s | 31.71 s | 2094 MB |
| 32 | FP32 | 75.66% | 5.06 s | 26.86 s | 4891 MB |
| 64 | AMP | 72.45% | 3.97 s | 20.49 s | 768 MB |
| 64 | FP32 | 73.72% | 5.41 s | 27.30 s | 1017 MB |
| 128 | AMP | 68.19% | 3.58 s | 18.95 s | 769 MB |
| 128 | FP32 | 65.07% | 5.80 s | 29.65 s | 1018 MB |
| 256 | AMP | 62.57% | 3.59 s | 18.88 s | 769 MB |
| 256 | FP32 | 65.13% | 5.99 s | 30.59 s | 1511 MB |
| 512 | AMP | 53.68% | 3.55 s | 19.86 s | 2099 MB |
| 512 | FP32 | 53.65% | 6.02 s | 32.54 s | 4896 MB |
| 1024 | AMP | 66.56% | 3.58 s | 20.71 s | 2397 MB |
| 1024 | FP32 | 68.07% | 6.06 s | 34.36 s | 5264 MB |
| 2048 | AMP | 54.40% | 3.55 s | 20.20 s | 4783 MB |
| 2048 | FP32 | 54.65% | 6.09 s | 34.73 s | 10524 MB |
| 4096 | AMP | 56.82% | 3.54 s | 23.58 s | 9555 MB |
| 4096 | FP32 | 56.41% | 110.21 s | 538.39 s | 13254 MB |

## Table 4 — Largest tested completed batch size

| Precision | Largest tested completed batch size | Final accuracy | Average epoch time | Peak memory | OOM? |
|---|---:|---:|---:|---:|---|
| FP32 | 4096 | 56.41% | 110.21 s | 13254 MB | No |
| AMP | 4096 | 56.82% | 3.54 s | 9555 MB | No |

Batch size 8192 was attempted but manually stopped before completion. There is no completed or OOM result for 8192. Thus, 4096 is the largest tested completed batch size, not a verified maximum GPU capacity.

## Discussion questions — explanatory answers

### 1. What is mixed precision training?
Mixed precision training uses more than one numerical precision during training. In this experiment, CUDA autocast uses FP16 for eligible operations while other operations retain appropriate precision. GradScaler scales the loss to help reduce gradient underflow during FP16 training.

### 2. Why can AMP improve training performance?
On supported NVIDIA GPUs, eligible operations can use Tensor Cores and lower-precision arithmetic. This can increase throughput and reduce memory traffic and activation memory. The actual gain depends on the model, batch size, hardware and workload.

### 3. What happened to training time and memory?
At the batch-128 baseline, AMP reduced average epoch time from 5.76 s to 3.60 s and peak allocated memory from 4894 MB to 2095 MB. At batch size 4096, AMP averaged 3.54 s per epoch compared with 110.21 s for FP32, and used 9555 MB compared with 13254 MB.

### 4. Does increasing batch size always improve accuracy or speed?
No. In these five-epoch runs, accuracy changed non-monotonically as batch size increased. Batch size 32 gave the highest measured sweep accuracy (75.66% FP32 and 75.94% AMP). Very large batches also showed that epoch time can rise substantially, particularly for FP32 at 4096.

### 5. What is the conclusion about FP32 and AMP?
For this CIFAR-10 CNN and GPU, AMP generally reduced peak allocated GPU memory and often reduced training time. Accuracy was broadly comparable to FP32, but it was not always higher. The best batch size depends on the trade-off between accuracy, time and memory.

## Conclusion

The experiment compared FP32 and CUDA automatic mixed precision training for a CNN on CIFAR-10 using an NVIDIA GeForce RTX 5060 Ti. At the batch-128 baseline, AMP achieved 67.91% test accuracy compared with 66.14% for FP32, while reducing average epoch time from 5.76 s to 3.60 s and peak allocated GPU memory from 4894 MB to 2095 MB. In the batch-size sweep, the highest measured accuracy was 75.94% with AMP at batch size 32. Both modes completed the 4096 batch-size test without OOM; the 8192 test was stopped and has no recorded result. Overall, AMP provided substantial speed and memory advantages in this experiment, although accuracy varied with batch size.

## Data notes

- `results.csv` contains 18 observed runs: two standalone baseline runs, 14 sweep runs for batch sizes 32 through 2048, and two additional runs at batch size 4096.
- The graph collapses duplicate mode/batch-size entries by retaining the later sweep result. Thus, the graph's batch-128 points come from the sweep, not the standalone baseline.
- `peak_mem_mb` is the PyTorch peak allocated-memory measurement reported by the experiment code.
