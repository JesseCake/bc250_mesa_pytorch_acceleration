# Print torchvulkan device info and verify a matmul against the CPU result.
import torch
import torchvulkan as tv

print("torch", torch.__version__)
if not tv.is_available():
    raise SystemExit("torchvulkan: no Vulkan device (check VK_DRIVER_FILES and Mesa RADV)")
print("device:", tv.get_device_name(0))
print(tv.get_device_properties(0))
free, total = tv.mem_get_info()
print(f"memory: {free / 2**30:.1f} GiB free of {total / 2**30:.1f} GiB")
if "llvmpipe" in tv.get_device_name(0).lower():
    print("WARNING: running on llvmpipe (CPU). Set VK_DRIVER_FILES to the RADV ICD.")

a, b = torch.randn(512, 512), torch.randn(512, 512)
gpu = (a.to("vulkan") @ b.to("vulkan")).cpu()
ok = torch.allclose(gpu, a @ b, atol=1e-3, rtol=1e-3)
print("matmul matches CPU:", ok)
raise SystemExit(0 if ok else 1)
