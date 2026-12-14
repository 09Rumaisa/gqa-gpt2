import torch
from transformers import GPT2LMHeadModel
from gqa_model import from_pretrained_gpt2, pool

dev, H, hd, d = "cuda", 12, 64, 768
x = torch.randint(0, 50257, (2, 256), device=dev)

for G in [6, 3, 1]:
    def expand(w):  # pooled [.., G*hd] -> copy each group's head back to all H heads
        p = pool(w, d, H, G, hd, "mean")
        lead = p.shape[:-1]
        return p.reshape(*lead, G, 1, hd).expand(*lead, G, H // G, hd).reshape(*lead, H * hd)

    hf = GPT2LMHeadModel.from_pretrained("gpt2").to(dev).eval()
    with torch.no_grad():
        for blk in hf.transformer.h:
            W, b = blk.attn.c_attn.weight, blk.attn.c_attn.bias
            Wq, Wk, Wv = W.split(d, dim=1)
            bq, bk, bv = b.split(d)
            W.copy_(torch.cat([Wq, expand(Wk), expand(Wv)], dim=1))
            b.copy_(torch.cat([bq, expand(bk), expand(bv)]))
        mine = from_pretrained_gpt2(G, "mean").to(dev).eval()
        diff = (mine(x) - hf(x).logits).abs().max().item()
    print(f"G={G}: max logit diff {diff:.2e}")