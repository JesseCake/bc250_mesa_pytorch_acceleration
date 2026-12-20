# Square GEMM throughput on Vulkan for fp32/fp16 at several sizes.
import time, torch, torchvulkan as tv
for dt in (torch.float32, torch.float16):
    for n in (1024, 2048, 4096):
        a = torch.randn(n, n, device="vulkan", dtype=dt); b = torch.randn(n, n, device="vulkan", dtype=dt)
        for _ in range(3): a @ b
        tv.synchronize(); it = 20; t0 = time.perf_counter()
        for _ in range(it): c = a @ b
        tv.synchronize(); s = (time.perf_counter() - t0) / it
        print(f"{str(dt):14s} n={n:5d}  {s*1000:7.2f} ms  {2*n**3/s/1e12:5.2f} TFLOPS", flush=True)
