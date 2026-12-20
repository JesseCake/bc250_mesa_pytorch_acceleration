# Time individual transformer ops fwd+bwd on Vulkan to find the slow one.
import time, torch, torch.nn as nn, torchvulkan as tv
B, T, D, H, V = 16, 256, 512, 8, 8192
def t(name, fn, it=5):
    fn(); tv.synchronize(); s = time.perf_counter()
    for _ in range(it): fn()
    tv.synchronize(); print(f"{name:28s} {(time.perf_counter()-s)/it*1000:8.2f} ms", flush=True)
x = torch.randn(B, T, D, device="vulkan", requires_grad=True)
lin = nn.Linear(D, 4 * D).to("vulkan"); ln = nn.LayerNorm(D).to("vulkan"); emb = nn.Embedding(V, D).to("vulkan"); head = nn.Linear(D, V).to("vulkan")
q = torch.randn(B, H, T, D // H, device="vulkan", requires_grad=True); k = q.detach().clone().requires_grad_(); v = q.detach().clone().requires_grad_()
idx = torch.randint(0, V, (B, T), device="vulkan"); tgt = torch.randint(0, V, (B * T,), device="vulkan")
data = torch.randint(0, V, (64, T + 1), device="vulkan")
t("linear fwd+bwd", lambda: lin(x).sum().backward())
t("layernorm fwd+bwd", lambda: ln(x).sum().backward())
t("gelu fwd+bwd", lambda: nn.functional.gelu(x).sum().backward())
t("sdpa causal fwd", lambda: nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True))
t("sdpa causal fwd+bwd", lambda: nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward())
t("embedding fwd", lambda: emb(idx))
t("embedding fwd+bwd", lambda: emb(idx).sum().backward())
t("head+CE fwd+bwd", lambda: nn.functional.cross_entropy(head(x).reshape(-1, V), tgt).backward())
t("index rows (data[randint])", lambda: data[torch.randint(0, 64, (B,))])
t("permute/reshape copy", lambda: x.detach().view(B, T, H, D // H).permute(0, 2, 1, 3).contiguous())
