# Strict-mode training smoke test: MLP and small CNN, fp32 / fp16-autocast, Vulkan vs CPU timings.
import time, traceback, torch, torch.nn as nn, torchvulkan as tv
torch.manual_seed(0)

def mlp(): return nn.Sequential(nn.Linear(1024, 2048), nn.GELU(), nn.Linear(2048, 2048), nn.GELU(), nn.Linear(2048, 10))
def cnn(): return nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
    nn.Flatten(), nn.Linear(128, 10))
DATA = {"mlp": lambda: torch.randn(256, 1024), "cnn": lambda: torch.randn(64, 3, 64, 64)}

def sync(dev):
    if dev == "vulkan": tv.synchronize()

def bench(name, dev, amp, steps=10):
    model = (mlp if name == "mlp" else cnn)().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y = DATA[name]().to(dev), torch.randint(0, 10, (DATA[name]().shape[0],)).to(dev)
    scaler = torch.amp.GradScaler(dev) if amp else None
    losses = []
    for i in range(steps + 2):
        if i == 2: sync(dev); t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev, dtype=torch.float16, enabled=amp):
            loss = nn.functional.cross_entropy(model(x), y)
        if amp: scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        else: loss.backward(); opt.step()
        losses.append(loss.item())
    sync(dev)
    ms = (time.perf_counter() - t0) / steps * 1000
    return ms, losses[0], losses[-1]

for name in ("mlp", "cnn"):
    for amp in (False, True):
        tag = f"{name} {'fp16-amp' if amp else 'fp32':8s}"
        try:
            ms, l0, l1 = bench(name, "vulkan", amp)
            cpu_ms = bench(name, "cpu", False, steps=5)[0] if not amp else float("nan")
            print(f"{tag} vulkan {ms:8.1f} ms/step   cpu(fp32) {cpu_ms:8.1f} ms/step   loss {l0:.3f} -> {l1:.3f}", flush=True)
        except Exception as e:
            print(f"{tag} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:300]}", flush=True)
