"""Shared utilities for the CIFAR-10 mixed-precision training experiment."""
import os, random, time, csv
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATASET = "CIFAR10"
EPOCHS = 5
RESULTS_FILE = "results.csv"
DATA_DIR = "./data"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def get_data(batch_size):
    train_ds = datasets.CIFAR10(root=DATA_DIR, train=True, download=True,
                                transform=transforms.ToTensor())
    test_ds = datasets.CIFAR10(root=DATA_DIR, train=False, download=True,
                               transform=transforms.ToTensor())
    train_tensor = torch.stack([img for img, _ in train_ds])
    mean = train_tensor.mean(dim=(0, 2, 3))
    std = train_tensor.std(dim=(0, 2, 3)).clamp_min(1e-7)
    norm = transforms.Normalize(mean.tolist(), std.tolist())
    train_ds.transform = transforms.Compose([transforms.ToTensor(), norm])
    test_ds.transform = transforms.Compose([transforms.ToTensor(), norm])
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=0, pin_memory=torch.cuda.is_available())
    return train_loader, test_loader

class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1,1)))
        self.classifier = nn.Linear(256, num_classes)
    def forward(self, x):
        return self.classifier(torch.flatten(self.features(x), 1))

def evaluate(model, loader, use_amp=False):
    model.eval(); correct=0; total=0
    with torch.no_grad():
        for images, labels in loader:
            images=images.to(DEVICE, non_blocking=True); labels=labels.to(DEVICE, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16,
                                enabled=(use_amp and DEVICE.type=="cuda")):
                outputs=model(images)
            correct += (outputs.argmax(1)==labels).sum().item(); total += labels.size(0)
    return 100.0*correct/total

def run_experiment(use_amp, batch_size, epochs=EPOCHS, lr=1e-3):
    if DEVICE.type != "cuda":
        raise RuntimeError("CUDA GPU is required for this experiment.")
    set_seed(42); torch.cuda.empty_cache()
    train_loader, test_loader=get_data(batch_size)
    model=SmallCNN().to(DEVICE)
    optimizer=optim.Adam(model.parameters(), lr=lr)
    criterion=nn.CrossEntropyLoss()
    scaler=torch.amp.GradScaler("cuda", enabled=use_amp)
    mode="AMP" if use_amp else "FP32"
    epoch_times=[]; peak_mem_mb=0
    for epoch in range(epochs):
        model.train()
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        start=time.perf_counter(); running_loss=0.0
        for images, labels in train_loader:
            images=images.to(DEVICE, non_blocking=True); labels=labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                outputs=model(images); loss=criterion(outputs, labels)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            running_loss += loss.item()
        torch.cuda.synchronize()
        peak_mem_mb=max(peak_mem_mb, int(torch.cuda.max_memory_allocated()/(1024**2)))
        elapsed=time.perf_counter()-start; epoch_times.append(elapsed)
        accuracy=evaluate(model, test_loader, use_amp)
        print(f"[{mode}] batch={batch_size} epoch {epoch+1}/{epochs} "
              f"time={elapsed:.2f}s loss={running_loss/max(1,len(train_loader)):.3f} "
              f"test acc={accuracy:.2f}%")
    avg_epoch_s=float(np.mean(epoch_times[1:])) if len(epoch_times)>1 else float(epoch_times[0])
    return {"mode":mode, "batch_size":int(batch_size), "epochs":int(epochs),
            "avg_epoch_s":round(avg_epoch_s,2), "total_s":round(sum(epoch_times),2),
            "final_acc":round(float(accuracy),2), "peak_mem_mb":int(peak_mem_mb)}

def save_result(result, filename=RESULTS_FILE):
    exists=os.path.exists(filename) and os.path.getsize(filename)>0
    with open(filename,"a",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=["mode","batch_size","epochs","avg_epoch_s",
                                             "total_s","final_acc","peak_mem_mb"])
        if not exists: writer.writeheader()
        writer.writerow(result)

if __name__ == "__main__":
    print("Device:", DEVICE, "| Dataset:", DATASET)
