import math, torch, torch.nn as nn, torch.nn.functional as F
from transformers import GPT2LMHeadModel

class GQAAttention(nn.Module):
    def __init__(self, d, n_head, n_kv):
        super().__init__()
        assert n_head % n_kv == 0
        self.H, self.G, self.hd = n_head, n_kv, d // n_head
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * n_kv * self.hd)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q(x).view(B, T, self.H, self.hd).transpose(1, 2)           # [B,H,T,hd]
        k, v = self.kv(x).split(self.G * self.hd, dim=2)
        k = k.view(B, T, self.G, self.hd).transpose(1, 2)                    # [B,G,T,hd]
        v = v.view(B, T, self.G, self.hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        return self.proj(y.transpose(1, 2).reshape(B, T, C))

class Block(nn.Module):
    def __init__(self, d, n_head, n_kv):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(d, eps=1e-5), nn.LayerNorm(d, eps=1e-5)
        self.attn = GQAAttention(d, n_head, n_kv)
        self.fc, self.fc_proj = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.fc_proj(F.gelu(self.fc(self.ln_2(x)), approximate="tanh"))

class GPT2GQA(nn.Module):
    def __init__(self, n_kv, n_layer=12, n_head=12, d=768, vocab=50257, n_ctx=1024):
        super().__init__()
        self.wte, self.wpe = nn.Embedding(vocab, d), nn.Embedding(n_ctx, d)
        self.h = nn.ModuleList([Block(d, n_head, n_kv) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d, eps=1e-5)

    def forward(self, ids):
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = self.wte(ids) + self.wpe(pos)
        for blk in self.h:
            x = blk(x)
        return self.ln_f(x) @ self.wte.weight.T          # tied output head

def pool(w, d_lead, H, G, hd, method):
    """w: [..., H*hd] -> [..., G*hd]. Pools the H heads into G groups."""
    shape = w.shape[:-1]
    w = w.reshape(*shape, G, H // G, hd)
    if method == "mean":
        out = w.mean(dim=-2)
    elif method == "first":
        out = w[..., 0, :]
    elif method == "random":
        out = torch.randn_like(w[..., 0, :]) * 0.02
    return out.reshape(*shape, G * hd)

def from_pretrained_gpt2(n_kv, method="mean", name="gpt2"):
    sd = GPT2LMHeadModel.from_pretrained(name).state_dict()
    sd = {k.replace("transformer.", ""): v for k, v in sd.items()}
    m = GPT2GQA(n_kv)
    H, hd, d = 12, 64, 768
    new = {"wte.weight": sd["wte.weight"], "wpe.weight": sd["wpe.weight"],
           "ln_f.weight": sd["ln_f.weight"], "ln_f.bias": sd["ln_f.bias"]}
    for i in range(12):
        p = f"h.{i}."
        W, b = sd[p + "attn.c_attn.weight"], sd[p + "attn.c_attn.bias"]   # W: [d, 3d] (x @ W)
        Wq, Wk, Wv = W.split(d, dim=1)
        bq, bk, bv = b.split(d, dim=0)
        new[p + "attn.q.weight"], new[p + "attn.q.bias"] = Wq.T, bq
        Wk, Wv = pool(Wk, d, H, n_kv, hd, method), pool(Wv, d, H, n_kv, hd, method)
        bk, bv = pool(bk, 1, H, n_kv, hd, method), pool(bv, 1, H, n_kv, hd, method)
        new[p + "attn.kv.weight"] = torch.cat([Wk, Wv], dim=1).T
        new[p + "attn.kv.bias"] = torch.cat([bk, bv], dim=0)
        new[p + "attn.proj.weight"] = sd[p + "attn.c_proj.weight"].T
        new[p + "attn.proj.bias"] = sd[p + "attn.c_proj.bias"]
        for ln in ("ln_1", "ln_2"):
            new[p + ln + ".weight"], new[p + ln + ".bias"] = sd[p + ln + ".weight"], sd[p + ln + ".bias"]
        new[p + "fc.weight"], new[p + "fc.bias"] = sd[p + "mlp.c_fc.weight"].T, sd[p + "mlp.c_fc.bias"]
        new[p + "fc_proj.weight"], new[p + "fc_proj.bias"] = sd[p + "mlp.c_proj.weight"].T, sd[p + "mlp.c_proj.bias"]
    m.load_state_dict(new)
    return m

@torch.no_grad()
def eval_ppl(model, ids, seq_len=1024, bs=8, device="cuda"):
    model.eval()
    n = len(ids) // seq_len
    chunks = ids[: n * seq_len].view(n, seq_len)
    loss_sum, count = 0.0, 0
    for i in range(0, n, bs):
        x = chunks[i:i + bs].to(device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                                    x[:, 1:].reshape(-1), reduction="sum").item()
        count += x[:, 1:].numel()
    return math.exp(loss_sum / count)