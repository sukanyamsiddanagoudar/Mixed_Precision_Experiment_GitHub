import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results.csv")
df = df.drop_duplicates(subset=["mode", "batch_size"], keep="last")
metrics = [
    ("avg_epoch_s", "Average Epoch Time (seconds)"),
    ("final_acc", "Final Test Accuracy (%)"),
    ("peak_mem_mb", "Peak GPU Memory (MB)")
]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (metric, title) in zip(axes, metrics):
    for mode in ["FP32", "AMP"]:
        subset = df[df["mode"] == mode].sort_values("batch_size")
        ax.plot(subset["batch_size"], subset[metric], marker="o", label=mode)
    ax.set_title(title); ax.set_xlabel("Batch Size"); ax.set_ylabel(title)
    ax.legend(); ax.grid(True)
plt.tight_layout()
plt.savefig("comparison.png", dpi=300)
plt.show()
print("Comparison graph saved as comparison.png")
