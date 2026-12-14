import math, torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

device = "cuda"
tok = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").to(device).eval()

# WikiText-103 test split, joined into one long text
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
text = "\n\n".join(ds["text"])
ids = tok(text, return_tensors="pt").input_ids[0]
print("Test tokens:", len(ids))

# Non-overlapping 1024-token chunks
seq_len = 1024
n_chunks = len(ids) // seq_len
total_loss, total_tokens = 0.0, 0
with torch.no_grad():
    for i in range(n_chunks):
        chunk = ids[i*seq_len:(i+1)*seq_len].unsqueeze(0).to(device)
        out = model(chunk, labels=chunk)
        total_loss += out.loss.item() * (seq_len - 1)
        total_tokens += seq_len - 1

ppl = math.exp(total_loss / total_tokens)
print(f"Baseline GPT-2 perplexity on WikiText-103 test: {ppl:.2f}")