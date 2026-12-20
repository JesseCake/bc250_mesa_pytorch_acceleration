# Sustained training soak: small GPT on synthetic tokens; logs ms/step every 10s.
# Usage: python gpt_soak.py <seconds>
import sys, time, torch, torch.nn as nn, torchvulkan as tv
dur = float(sys.argv[1]); torch.manual_seed(0)
V, D, L, H, T, B = 8192, 512, 8, 8, 256, 16
class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.ln1 = nn.LayerNorm(D); s.ln2 = nn.LayerNorm(D)
        s.qkv = nn.Linear(D, 3 * D); s.proj = nn.Linear(D, D)
        s.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))
    def forward(s, x):
        q, k, v = s.qkv(s.ln1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + s.mlp(s.ln2(x))
class GPT(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(V, D); s.pos = nn.Parameter(torch.zeros(T, D))
        s.blocks = nn.Sequential(*[Block() for _ in range(L)]); s.ln = nn.LayerNorm(D); s.head = nn.Linear(D, V)
    def forward(s, idx): return s.head(s.ln(s.blocks(s.emb(idx) + s.pos)))
m = GPT().to("vulkan"); opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
print(f"params {sum(p.numel() for p in m.parameters())/1e6:.1f}M", flush=True)
# fixed small corpus so loss can actually fall
data = torch.randint(0, V, (64, T + 1)).to("vulkan")
t_start = time.time(); win_t = time.perf_counter(); win_n = 0; step = 0
while time.time() - t_start < dur:
    b = data[torch.randint(0, 64, (B,))]
    loss = nn.functional.cross_entropy(m(b[:, :-1]).reshape(-1, V), b[:, 1:].reshape(-1))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1; win_n += 1
    if time.perf_counter() - win_t >= 10:
        l = loss.item(); now = time.perf_counter(); ms = (now - win_t) / win_n * 1000
        print(f"t={time.time()-t_start:5.0f}s step {step:5d}  {ms:6.1f} ms/step  {B*T/ms*1000:7.0f} tok/s  loss {l:.3f}", flush=True)
        win_t = now; win_n = 0
