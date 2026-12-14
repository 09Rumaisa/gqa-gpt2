import torch
from datasets import load_dataset
from transformers import AutoTokenizer, GPT2LMHeadModel
from gqa_model import from_pretrained_gpt2, eval_ppl

dev = "cuda"
tok = AutoTokenizer.from_pretrained("gpt2")

# ---- Test 1: correctness. G=12 must match original GPT-2 exactly ----
mine = from_pretrained_gpt2(12, "mean").to(dev).eval()
hf = GPT2LMHeadModel.from_pretrained("gpt2").to(dev).eval()
x = torch.randint(0, 50257, (2, 256), device=dev)
with torch.no_grad():
    diff = (mine(x) - hf(x).logits).abs().max().item()
print(f"Max logit difference vs original GPT-2 (G=12): {diff:.2e}")
del mine, hf

# ---- Data ----
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
ids = tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]

# ---- Test 2: perplexity of G=12 should be about 29.95 ----
m = from_pretrained_gpt2(12, "mean").to(dev)
print(f"G=12 perplexity: {eval_ppl(m, ids):.2f}  (baseline was 29.95)")
del m

# ---- Zero-shot conversion sweep (no training) ----
print("\nPerplexity right after conversion, no training:")
print("G\tmean\tfirst\trandom")
for G in [12, 6, 4, 3, 2, 1]:
    row = []
    for method in ["mean", "first", "random"]:
        torch.manual_seed(0)
        m = from_pretrained_gpt2(G, method).to(dev)
        row.append(eval_ppl(m, ids))
        del m
    print(f"{G}\t" + "\t".join(f"{v:.1f}" for v in row))