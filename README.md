# Grouped-Query Attention on GPT-2: a small-scale replication

Re-implementation of **GQA** (Ainslie et al., EMNLP 2023) on GPT-2 small. The project converts a pretrained multi-head-attention (MHA) model into multi-query (MQA) and grouped-query (GQA) variants by mean-pooling key/value heads, uptrains each variant briefly on WikiText-103, and measures the trade-off between **quality** (perplexity), **decoding speed**, and **KV-cache memory**.

> **Paper:** [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://aclanthology.org/2023.emnlp-main.298/) · [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
>
> **Scale difference:** the paper uses T5-XXL (encoder-decoder, TPUs, ~600 TPUv3 chip-days of uptraining). This project uses GPT-2 small (124M, decoder-only) on a single consumer GPU with 20M uptraining tokens. It reproduces the *method* and tests whether the paper's *qualitative* claims hold at small scale. It is not a replication of the paper's numbers.

## Key results

GPT-2 small, 12 heads. G = number of key/value groups (12 = MHA, 1 = MQA). Every variant gets the same 20M-token uptraining budget, so the **G = 12 row is the control**: plain GPT-2 trained on the same data.

| G | Test perplexity | vs. control | Decode tokens/s (batch 64, ctx 960) | Speedup vs. MHA | KV cache per token |
|---|---|---|---|---|---|
| 12 (MHA, control) | 17.53 | — | 7,036 | 1.00× | 36 KiB |
| 6 | 21.30 | +21% | 10,256 | 1.46× | 18 KiB |
| 4 | 24.06 | +37% | 12,852 | 1.83× | 12 KiB |
| 3 | 26.86 | +53% | 14,537 | 2.07× | 9 KiB |
| 2 | 31.60 | +80% | 16,903 | 2.40× | 6 KiB |
| 1 (MQA) | 43.71 | +149% | 19,937 | 2.83× | 3 KiB |

Original GPT-2 (no extra training) scores 29.95 on the same test set.
## Dataset

We use the [WikiText-103 Raw dataset](https://huggingface.co/datasets/Salesforce/wikitext),
specifically the `wikitext-103-raw-v1` configuration.

The dataset contains three splits:
- Train: used for model uptraining.
- Validation: used to monitor training progress.
- Test: used for final perplexity evaluation.

We tokenize the text using the GPT-2 tokenizer.

**What the data supports**
- KV-cache size falls exactly in proportion to G (checked analytically against the benchmark).
- At large batch and long context, fewer KV heads give clearly higher decoding throughput (up to ~2.8× for MQA).
- At batch size 1, throughput is flat across G (decoding is overhead-bound for a model this small).
- Mean-pooled conversion with no training is badly broken for every G < 12 (perplexity 700 to 1,300), but 20M tokens of uptraining recovers most of the loss.
- At this small budget, GQA does **not** match MHA quality: G = 6 is still 21% worse than the control. The paper's "close to MHA" result was measured on a much larger model with far more uptraining, so these results neither confirm nor contradict it.



## Repository layout

```
gqa_model.py        GQA attention, GPT-2 -> GQA conversion (mean / first / random), perplexity eval
baseline_ppl.py     perplexity of the original GPT-2 (reference number: 29.95)
test_and_sweep.py   correctness test (G=12 must equal original GPT-2) + zero-shot conversion sweep
test_grouping.py    checks the G<12 grouping against an equivalent plain GPT-2
uptrain.py          uptraining script (one run per G)
benchmark_speed.py  KV-cache decoding speed and memory benchmark
make_plots.py       rebuilds all figures and results/summary.csv from the CSVs
results/            per-run training curves, benchmark.csv, summary.csv
logs/               raw training logs
figures/            plots used in the report
```

## Reproducing

Tested with Python 3.12, PyTorch 2.14.1 (CUDA 13.0 build), NVIDIA RTX 5060 Ti. Install PyTorch first from [pytorch.org](https://pytorch.org), then:

```bash
pip install -r requirements.txt

python baseline_ppl.py                 # original GPT-2 baseline
python test_and_sweep.py               # correctness test + zero-shot conversion sweep
python test_grouping.py                # optional extra check for G < 12

# uptraining: ~13 minutes per run at ~25k tokens/s
for G in 12 6 4 3 2 1; do python uptrain.py --n_kv $G --tokens 20e6 --eval_every 50; done

python benchmark_speed.py              # writes results/benchmark.csv
python make_plots.py                   # writes figures/ and results/summary.csv
```

On Windows Command Prompt, run the six `uptrain.py` commands one after another instead of using the `for` loop. The first `uptrain.py` run tokenizes WikiText-103 and caches it as `data_*.npy`, which takes a few minutes.

If you run out of GPU memory during uptraining, add `--micro_bs 2`.

## Method in brief

1. **Attention module.** `GQAAttention` takes `num_kv_heads`: H gives MHA, 1 gives MQA, in between gives GQA. The model code does not copy K/V up to H heads: training uses `scaled_dot_product_attention(..., enable_gqa=True)`, and the decoding benchmark stores only G K/V heads in the cache and groups the queries to match, so the cache savings are real.
2. **Conversion.** GPT-2's fused `c_attn` weight is split into Q, K, V. K and V heads inside each group are mean-pooled (paper's method), or replaced by the first head or random weights (the paper's ablations).
3. **Uptraining.** AdamW (lr 2e-4, betas 0.9/0.95, weight decay 0.1), 5% warmup then cosine decay to 10% of peak, bf16 autocast, gradient clipping 1.0, 32 sequences × 1024 tokens per step, 20M tokens in total, seed 0. All weights are trained.
4. **Evaluation.** Perplexity on the WikiText-103 test split in fp32, non-overlapping 1024-token windows. Validation perplexity (bf16) is logged during training.
5. **Benchmark.** Decoding with a preallocated KV cache, bf16, timed with CUDA events (median of 3 repetitions of 32 steps) for G ∈ {12, 6, 4, 3, 2, 1}, batch ∈ {1, 8, 32, 64}, context ∈ {128, 256, 512, 960}.

## Limitations

- Single training run per configuration (one seed), so no confidence intervals.
- Only 20M uptraining tokens; the models are still improving at the end of training (see `figures/fig2_uptraining_curves.png`).
- GPT-2 was pretrained on web text, so training on WikiText also adapts the model to a new domain. The G = 12 control accounts for this; always compare against it, not against the original 29.95.
- Speed numbers come from a custom decoding loop with random weights on one consumer GPU, with no CUDA graphs and no fused kernels. Individual measurements are noisy (a few outliers are visible in `results/benchmark.csv`), and small differences between neighbouring G values should not be over-interpreted.
- Decoder-only 124M model and perplexity only; the paper used encoder-decoder T5 and ROUGE/BLEU/F1.

## Citation

```bibtex
@inproceedings{ainslie-etal-2023-gqa,
  title     = {{GQA}: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints},
  author    = {Ainslie, Joshua and Lee-Thorp, James and de Jong, Michiel and Zemlyanskiy, Yury and Lebr{\'o}n, Federico and Sanghai, Sumit},
  booktitle = {Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing},
  pages     = {4895--4901},
  year      = {2023},
  address   = {Singapore},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2023.emnlp-main.298/}
}
```

## Author

Rumaisa Siddiqa, Syeda Masooma Shah — NLP course project. Code and results are released under the MIT license.
