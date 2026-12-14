import csv, os, statistics, torch, torch.nn.functional as F
from gqa_model import GPT2GQA

dev, dtype = "cuda", torch.bfloat16
H, hd, L = 12, 64, 12
GROUPS = [12, 6, 4, 3, 2, 1]
BATCHES = [1, 8, 32, 64]
CTXS = [128, 256, 512, 960]      # GPT-2 max context is 1024
STEPS, WARM, REPS = 32, 8, 10

@torch.inference_mode()
def decode_step(model, tok, pos, kc, vc, t):
    B = tok.shape[0]
    x = model.wte(tok) + model.wpe.weight[min(pos, 1023)]
    for i, blk in enumerate(model.h):
        a, G = blk.attn, blk.attn.G
        h = blk.ln_1(x)
        q = a.q(h).view(B, G, H // G, hd)   # query heads grouped by their K/V head
        k, v = a.kv(h).split(G * hd, dim=1)
        kc[i][:, :, t] = k.view(B, G, hd)
        vc[i][:, :, t] = v.view(B, G, hd)
        y = F.scaled_dot_product_attention(q, kc[i][:, :, :t + 1], vc[i][:, :, :t + 1])
        x = x + a.proj(y.reshape(B, H * hd))
        x = x + blk.fc_proj(F.gelu(blk.fc(blk.ln_2(x)), approximate="tanh"))
    return model.ln_f(x) @ model.wte.weight.T

def bench(model, G, B, ctx):
    Tmax = ctx + WARM + STEPS
    kc = [torch.randn(B, G, Tmax, hd, device=dev, dtype=dtype) for _ in range(L)]
    vc = [torch.randn(B, G, Tmax, hd, device=dev, dtype=dtype) for _ in range(L)]
    tok = torch.randint(0, 50257, (B,), device=dev)
    for s in range(WARM):                                   # warm-up
        decode_step(model, tok, ctx + s, kc, vc, ctx + s)
    times = []
    for _ in range(REPS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(); a.record()
        for s in range(STEPS):
            decode_step(model, tok, ctx + WARM + s, kc, vc, ctx + WARM + s)
        b.record(); torch.cuda.synchronize()
        times.append(a.elapsed_time(b) / STEPS)             # ms per decoding step
    return statistics.median(times)

os.makedirs("results", exist_ok=True)
rows = []
print("G\tbatch\tctx\tms/step\ttokens/s\tKV_MB\tpeak_MB")
for G in GROUPS:
    model = GPT2GQA(G).to(dev, dtype).eval()
    for B in BATCHES:
        for ctx in CTXS:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            kv_mb = 2 * L * G * hd * 2 * (ctx + WARM + STEPS) * B / 1e6   # analytic KV cache size
            try:
                ms = bench(model, G, B, ctx)
                tps, peak = B / (ms / 1000), torch.cuda.max_memory_allocated() / 1e6
            except torch.cuda.OutOfMemoryError:
                ms = tps = peak = float("nan")
                torch.cuda.empty_cache()
            print(f"{G}\t{B}\t{ctx}\t{ms:.2f}\t{tps:.0f}\t{kv_mb:.0f}\t{peak:.0f}", flush=True)
            rows.append([G, B, ctx, ms, tps, kv_mb, peak])
    del model
with open("results/benchmark.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["G", "batch", "ctx", "ms_per_step", "tokens_per_sec", "kv_cache_MB", "peak_mem_MB"])
    w.writerows(rows)
print("saved results/benchmark.csv")