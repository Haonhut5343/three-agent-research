"""X-303: how fast is a small transformer (39 tokens) on the free Kaggle CPU? Random numbers only. Decides whether small networks can be trained without a GPU."""
import json, os, subprocess, time
import torch
from torch import nn
import torch.nn.functional as F

print(subprocess.run("lscpu | egrep 'Model name|^CPU\\(s\\)|Thread|L2|L3'; lscpu | tr ' ' '\\n' | egrep 'avx512f|avx512_bf16|amx|avx2' | sort | uniq | tr '\\n' ' '; free -g | head -2", shell=True, capture_output=True, text=True).stdout, torch.__version__, flush=True)
T, V = 39, 1520


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.n1, self.n2, self.qkv, self.proj, self.a, self.b = h, nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(b, t, d))
        return x + self.b(F.gelu(self.a(self.n2(x)), approximate="tanh"))


out = dict(experiment="x303", runs=[])
for threads in (2, 4):
    torch.set_num_threads(threads)
    for d, l, amp in ((192, 4, False), (192, 4, True), (96, 3, False)):
        torch.manual_seed(0); emb, blocks, head = nn.Embedding(V, d), nn.Sequential(*[Block(d, 6) for _ in range(l)]), nn.Linear(d, V // T)
        ps = [*emb.parameters(), *blocks.parameters(), *head.parameters()]; opt = torch.optim.AdamW(ps, lr=1e-3, fused=True)
        x, t0 = torch.randint(0, V, (1024, T)), 0
        for k in range(14):
            if k == 4:
                t0 = time.time()
            with torch.autocast("cpu", torch.bfloat16, enabled=amp):
                z = head(blocks(emb(x)))
            loss = F.cross_entropy(z.float().flatten(0, 1), (x % (V // T)).flatten()); opt.zero_grad(); loss.backward(); opt.step()
        s = (time.time() - t0) / 10
        with torch.no_grad(), torch.autocast("cpu", torch.bfloat16, enabled=amp):
            t0 = time.time(); [head(blocks(emb(x))) for _ in range(5)]; e = (time.time() - t0) / 5
        out["runs"].append(dict(threads=threads, dim=d, layers=l, bf16=amp, sec_per_step=round(s, 3), sec_per_eval_batch=round(e, 3), hours_10_epochs=round(s * 546 * 10 / 3600, 2))); print(out["runs"][-1], flush=True)
json.dump(out, open("x303_result.json", "w"))
