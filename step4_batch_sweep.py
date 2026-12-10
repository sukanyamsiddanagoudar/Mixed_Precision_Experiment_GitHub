import torch
from lab_common import run_experiment, save_result

# Recorded completed sweep sizes. Running this script retrains and appends rows.
BATCH_SIZES = [32, 64, 128, 256, 512, 1024, 2048, 4096]

for batch_size in BATCH_SIZES:
    for use_amp in [False, True]:
        try:
            result = run_experiment(use_amp=use_amp, batch_size=batch_size)
            print(result)
            save_result(result)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                print(f"OOM: batch_size={batch_size}, AMP={use_amp}")
                torch.cuda.empty_cache()
            else:
                raise
