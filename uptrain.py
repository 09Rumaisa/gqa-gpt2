import argparse, csv, math, os, time
import numpy as np, torch, torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer
from gqa_model import from_pretrained_gpt2, eval_ppl

p = argparse.ArgumentParser()
p.add_argument("--n_kv", type=int, required=True)      # 12=MHA control, 1=MQA
p.add_argument("--method", default="mean")
p.add_argument("--tokens", type=float, default=20e6)   # training token budget
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--micro_bs", type=int, default=4)      # lower to 2 if out of memory
p.add_argument("--batch_seqs", type=int, default=32)   # sequences per optimizer step
p.add_argument("--eval_every", type=int, default=100)
args = p.parse_args()

dev, SEQ = "cuda", 1024

def get_tokens(split):
    path = f"data_{split}.npy"
    if os.path.exists(path):
        return torch.from_numpy(np.load(path).astype(np.int64))
    tok = AutoTokenizer.from_pretrained("gpt2")
    lines = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)["text"]
    if split != "train":      # same tokenization as the baseline test
        arr = np.array(tok("\n\n".join(lines))["input_ids"], dtype=np.uint16)
    else:                     # train is big, so tokenize in pieces
        parts = [np.array(tok("\n\n".join(lines[i:i + 5000]))["input_ids"], dtype=np.uint16)
                 for i in range(0, len(lines), 5000)]
        arr = np.concatenate(parts)
    np.save(path, arr)
    return torch.from_numpy(arr.astype(np.int64))

torch.manual_seed(0)
train, val, test = get_tokens("train"), get_tokens("validation"), get_tokens("test")
print("train tokens:", len(train))

model = from_pretrained_gpt2(args.n_kv, args.method).to(dev)
accum = args.batch_seqs // args.micro_bs
tok_per_step = args.batch_seqs * SEQ
total_steps = int(args.tokens // tok_per_step)
warmup = max(1, int(0.05 * total_steps))
name = f"G{args.n_kv}_{args.method}_{int(args.tokens / 1e6)}M"

decay = [q for q in model.parameters() if q.dim() >= 2]
nodecay = [q for q in model.parameters() if q.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                         {"params": nodecay, "weight_decay": 0.0}],
                        lr=args.lr, betas=(0.9, 0.95))

def lr_at(s):
    if s < warmup:
        return args.lr * (s + 1) / warmup
    prog = (s - warmup) / max(1, total_steps - warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

n_seq = len(train) // SEQ
data = train[: n_seq * SEQ].view(n_seq, SEQ)
perm = torch.randperm(n_seq)

def val_ppl():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return eval_ppl(model, val, bs=8)

os.makedirs("results", exist_ok=True); os.makedirs("checkpoints", exist_ok=True)
rows, last_loss, t0 = [], float("nan"), time.time()
model.train()
for step in range(total_steps + 1):
    if step % args.eval_every == 0 or step == total_steps:
        v = val_ppl(); model.train()
        el = time.time() - t0
        print(f"step {step}/{total_steps}  tokens {step * tok_per_step / 1e6:.1f}M  "
              f"train_loss {last_loss:.3f}  val_ppl {v:.2f}  elapsed {el / 60:.1f} min", flush=True)
        rows.append((step, step * tok_per_step, last_loss, v))
    if step == total_steps:
        break
    for g in opt.param_groups:
        g["lr"] = lr_at(step)
    opt.zero_grad(set_to_none=True)
    loss_acc = 0.0
    for a in range(accum):
        idx = perm[(step * args.batch_seqs + a * args.micro_bs + torch.arange(args.micro_bs)) % n_seq]
        x = data[idx].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)),
                               x[:, 1:].reshape(-1)) / accum
        loss.backward()
        loss_acc += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    last_loss = loss_acc

test_ppl = eval_ppl(model, test)   # fp32, same method as the baseline 29.95
print(f"FINAL {name}: test perplexity {test_ppl:.2f}")
with open(f"results/{name}.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["step", "tokens", "train_loss", "val_ppl"]); w.writerows(rows)
    w.writerow(["test_ppl_fp32", test_ppl, "", ""])
torch.save(model.state_dict(), f"checkpoints/{name}.pt")