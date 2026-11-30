# `coregrad-Byte` Architecture Blueprint & Custom-Language Guide

This document is the structural map of **`coregrad-75m-hnet-v2-conv` (`coregrad-75m-byte v1.0`)** — our tokenizer-free, **74.73M-parameter (`74.47M` active non-embedding = `99.7%` compute)** multi-script cognitive core trained from scratch on a single **RTX 4070 Ti (12 GB VRAM)** across **9 languages / 6 disjoint scripts** (`EN, DE, FR, LA, GRC, AR, SA, BO, ZH`) plus `code`, `finemath`, and `cosmo`.

Every layer in the diagram links directly to its PyTorch implementation, the [Study Guide](STUDY_GUIDE.md) chapter explaining the technique, and the controlled ablation in [EXPERIMENTS.md](EXPERIMENTS.md) that locked the design decision.

---

## 1. End-to-End Model Structure (`coregrad-75m-hnet-v2-conv`)

**Config:** [`configs/model_75m_hnet_v2_conv.yaml`](../configs/model_75m_hnet_v2_conv.yaml) · **Code:** [`src/coregrad/model/hnet.py`](../src/coregrad/model/hnet.py) · **Tokenizer:** [`src/coregrad/tokenizer/byte_tok.py`](../src/coregrad/tokenizer/byte_tok.py)

```mermaid
flowchart TD
    IN["Raw UTF-8 Bytes (0..255) + 32 Special Protocol Tokens (256..287)<br/>Vocab V = 288 | Sequence Length L = 4,096 B (pretrain) / 8,192 B (Stage 2 & inference)"]
    EMB["Tied Byte Embedding<br/>(288 x 896 = 0.26M params — only 0.35% of model!)"]
    CONV["Residual-Init Causal Depthwise Conv1d (k = 4)<br/>Natively fuses 2-4 byte UTF-8 multi-byte codepoints (GRC, AR, SA, BO, ZH)"]
    ENC["Local Byte Encoder: 2x LocalByteBlock (W = 256 FlexAttention)<br/>d = 896 | GQA 14Q / 7KV | QK-Norm | RoPE | SwiGLU (d_ff = 2,304)"]
    ROUTER["H-Net Cosine-Similarity Boundary Router + Entropy-Adaptive Loss<br/>p_t = 0.5 * (1 - cos(q_t, k_{t-1})) | b_t = 1[p_t >= 0.5]<br/>Pretrain replay: target_bits = 5.8 bits/chunk | Masked SFT: target_R = 4.5"]
    DOWN["Dynamic Downsampler (chunk_bucket = 64 for torch.compile)<br/>Packs L bytes -> M variable-length chunks (M ~ L / 4.5)"]
    CORE["Global Cognitive Core: 4x3 Shared Outer-GRU Depth-RNN (12 eff. layers)<br/>Full Causal Flash SDPA at chunk resolution | Prelude re-injection + GRU gate"]
    UP["Parallel O(log M) Causal EMA Scan + STE Confidence Upsampler<br/>Broadcasts chunk states back to L bytes with exact boundary gradients"]
    SKIP["Residual Skip Fusion<br/>h_dec_in = x_enc + upsampled_core"]
    DEC["Local Byte Decoder: 2x LocalByteBlock (W = 256 FlexAttention)<br/>Autoregressive byte-level reconstruction with zero phase aliasing"]
    HEAD["Final RMSNorm + Tied 288-Way LM Head<br/>Exact tokenizer-agnostic loss: BPB = CE / ln(2)<br/>Inference: UTF-8 valid next-byte state-machine mask"]

    IN --> EMB --> CONV --> ENC
    ENC --> ROUTER --> DOWN --> CORE --> UP --> SKIP
    ENC -- "Byte-level residual skip (x_enc)" --> SKIP
    SKIP --> DEC --> HEAD
```

### Exact Tensor Shapes & Parameter Budget (`L = 8,192 B`, `d = 896`)

```text
Input IDs        : (B, 8192)              uint16 in [0..287]  (256 UTF-8 bytes + 32 protocol slots)
  └─ tok_emb     : (B, 8192, 896)         0.26M params (tied with lm_head)
  └─ local_conv  : (B, 8192, 896)         0.004M params (causal depthwise Conv1d, k=4, residual-scaled)
  └─ enc_blocks  : (B, 8192, 896)         2 x LocalByteBlock (sliding window W=256, GQA 14Q/7KV)  [17.5M]
       │
       ├─(skip)────────────────────────────────────────────────────────────────────┐
       ▼                                                                           │
  └─ router      : p_t in [0,1], b_t in {0,1}   q_proj + k_proj + LayerNorm        [1.6M]
       ▼
  └─ downsample  : (B, M_pad, 896)        M ~ 1,800 chunks, padded to multiple of 64
  └─ core_blocks : (B, M_pad, 896)        4 unique TransformerBlocks looped 3x     [35.1M + 2.4M GRU]
       │           Outer-GRU recurrence:  h^(k) = (1 - g) * h^(k-1) + g * F(norm(h^(k-1) + p_0 + e_k))
       ▼
  └─ ema + ste   : (B, 8192, 896)         Parallel O(log M) EMA scan + STE gate
       │                                                                           │
       └───────────────────────────(+)─────────────────────────────────────────────┘
                                    ▼
  └─ dec_blocks  : (B, 8192, 896)         2 x LocalByteBlock (W=256)               [17.5M]
  └─ lm_head     : (B, 8192, 288)         weight-tied with tok_emb                 [0.0M extra]
──────────────────────────────────────────────────────────────────────────────────────────────────
Total: 74.73M params | Active non-embedding: 74.47M (99.7%) | Effective depth: 2 + 4x3 + 2 = 16
```

---

## 2. Layer-by-Layer Guide: Code, Study Guide & Empirical Proof

| Layer / Component | Code Anchor | Study Guide Explanation | Why We Locked It (Measured Proof) |
| :--- | :--- | :--- | :--- |
| **Raw UTF-8 + 32 Protocol Slots (`V=288`)** | [`ByteTokenizer`](../src/coregrad/tokenizer/byte_tok.py#L32) | [Ch. 10.1–10.2](STUDY_GUIDE.md#chapter-10--beyond-bpe-self-learned-utf-8-dynamic-patching-h-net--multilingual-capacity-scaling) | Eliminates the `33M–67M` multilingual BPE embedding tax (`0.26M` emb = `0.35%` of model), prevents space-sensitive BPE token aliasing in `coregrad-DSL`, and allows adding unseen languages/scripts later with **zero tokenizer changes** ([EXPERIMENTS.md §5.1](EXPERIMENTS.md)). |
| **Residual-Init Causal `Conv1d(k=4)`** | [`CoreGradByteLM.__init__`](../src/coregrad/model/hnet.py#L380) · [`_init_all_weights`](../src/coregrad/model/hnet.py#L432) | [Ch. 10.2](STUDY_GUIDE.md#102-why-fixed-stride-byte-compression-fails--and-how-h-net-solves-it) | Costs only `+4k` params (`d=896`), fuses 2–4 byte UTF-8 characters before the encoder, locks compression cleanly onto `R ≈ 4.53`, cuts VRAM `−0.91 GB`, speeds training `+7.4%`, and improves code BPB by `−0.023` ([EXPERIMENTS.md §5.2 Arm 7](EXPERIMENTS.md)). Residual-scaled init prevents the Kaiming shortcut trap (`wRMS 0.291 → 0.085`). |
| **Uniform Width (`d_byte == d_core = 896`)** | [`HNetConfig`](../src/coregrad/model/hnet.py#L50) | [Ch. 4](STUDY_GUIDE.md#chapter-4--modern-compact-transformer-architecture) · [Ch. 10.2](STUDY_GUIDE.md#102-why-fixed-stride-byte-compression-fails--and-how-h-net-solves-it) | Shrinking `d_byte < d_core` starved byte reconstruction and the 288-way head (`+0.019 to +0.034 BPB` worse); uniform `d_byte == d_core` uses `nn.Identity()` bridges with zero projection bottleneck ([EXPERIMENTS.md §5.2 Arms 1, 5, 6](EXPERIMENTS.md)). |
| **Local Sliding-Window Enc/Dec (`W=256`, `FlexAttention`)** | [`SlidingWindowAttention`](../src/coregrad/model/hnet.py#L179) · [`LocalByteBlock`](../src/coregrad/model/hnet.py#L231) | [Ch. 4](STUDY_GUIDE.md#chapter-4--modern-compact-transformer-architecture) · [Ch. 10.2](STUDY_GUIDE.md#102-why-fixed-stride-byte-compression-fails--and-how-h-net-solves-it) | $O(L \cdot W)$ local byte complexity with QK-Norm, Pre-RMSNorm, GQA (`14Q/7KV`), and SwiGLU. Because window offsets never exceed 256, models pretrained at `L=4,096` extrapolate **zero-shot to `L=8,192`** with strictly better BPB on `12/12` domains ([EXPERIMENTS.md §5.2, §5.4](EXPERIMENTS.md)). |
| **Cosine Boundary Router + Entropy-Adaptive Loss** | [`HNetRouter`](../src/coregrad/model/hnet.py#L266) · [`compute_ratio_loss`](../src/coregrad/model/hnet.py#L284) | [Ch. 10.2](STUDY_GUIDE.md#102-why-fixed-stride-byte-compression-fails--and-how-h-net-solves-it) | Learns boundaries end-to-end with zero hand-coded parsing rules. Per-sequence `target_bits = 5.8` (computed from detached byte CE on unmasked pretraining replay; guarded to crisp `target_ratio = 4.5` on masked SFT) equalizes information density across all 6 scripts (`4.08–4.84 Bits/Chunk`, `bo = 6.05 B/chk`, `zh = 2.54 B/chk`) with zero throughput penalty ([EXPERIMENTS.md §5.5–5.6](EXPERIMENTS.md)). |
| **`chunk_bucket = 64` + Train-Only `--compile-blocks`** | [`_downsample`](../src/coregrad/model/hnet.py#L538) · [`train_byte.py`](../scripts/train_byte.py#L154) | [Ch. 1](STUDY_GUIDE.md#chapter-1--the-cognitive-core-thesis--hardware-budgeting) | Pads variable chunk counts `M` to multiples of 64 and swaps compiled blocks back to eager during eval/generation — preventing Dynamo `recompile_limit` fallback and delivering **`+40–51%` throughput** and **`−2–3 GB` VRAM** ([EXPERIMENTS.md §5.2](EXPERIMENTS.md)). |
| **`4×3` Shared Outer-GRU Global Core** | [`_run_global_core`](../src/coregrad/model/hnet.py#L493) · [`TransformerBlock`](../src/coregrad/model/transformer.py#L167) | [Ch. 4](STUDY_GUIDE.md#chapter-4--modern-compact-transformer-architecture) · [Ch. 9](STUDY_GUIDE.md#chapter-9--phase-4--5-empirical-milestones-summary) | Decouples reasoning depth (`16` effective layers) from parameter count (`35M` core weights). Outer-GRU gating + prelude re-injection eliminates looped repetition attractors (cutting greedy `rep4` to a project-low **`24%`**) and beats iso-parameter dense baselines by `−0.046 BPB` ([EXPERIMENTS.md §2.3](EXPERIMENTS.md)). |
| **Parallel $O(\log M)$ EMA Scan + STE Upsampler** | [`parallel_ema_scan`](../src/coregrad/model/hnet.py#L340) · [`_upsample`](../src/coregrad/model/hnet.py#L562) | [Ch. 10.2](STUDY_GUIDE.md#102-why-fixed-stride-byte-compression-fails--and-how-h-net-solves-it) | Smooths chunk transitions causally in $O(\log M)$ parallel GPU ops (avoiding Python/sequential scan stalls) and propagates exact gradients into both chosen and unchosen boundary decisions via the straight-through confidence gate $g_t$. |
| **Muon + AdamW Hybrid Optimizer & WSD Schedule** | [`Muon`](../src/coregrad/train/optim.py#L29) · [`build_optimizer`](../src/coregrad/train/optim.py#L111) | [Ch. 5](STUDY_GUIDE.md#chapter-5--muon-optimizer--wsd-learning-rate-schedule) | Fixed Keller Jordan `sqrt(max(1, m/n))` scaling + full weight decay (`muon_lr=0.015, wd=0.05` → stationary `wRMS_eq ≈ 0.190 * sqrt(muon_lr/wd)`) keeps activations rock-stable (`actRMS = 2.4–4.2`) while AdamW handles embeddings, norms, biases, and router projections. WSD plateaus (`ckpt_4.0GB.pt`, `ckpt_8.0GB.pt`) allow infinite branching without restarting. |
| **Interleaved Pre/Post WSD + `coregrad-DSL` + Doc-ID Polish** | [`train_byte.py`](../scripts/train_byte.py) · [`prepare_multilingual_sft.py`](../scripts/prepare_multilingual_sft.py) · [`dsl.py`](../src/coregrad/tools/dsl.py) | [Ch. 6](STUDY_GUIDE.md#chapter-6--tool-protocol-safe-sandboxing--synthetic-environments) · [Ch. 7](STUDY_GUIDE.md#chapter-7--packed-masked-sft--verifiable-rl-grpo) | Mixing 50% assistant-masked tool/`coregrad-DSL`/RAG trajectories into the `8 KB` WSD decay eliminates catastrophic forgetting (**improving** 12-domain BPB `1.1125 → 1.0177`), while `--randomize-doc-ids` breaks the `d0xx` byte-copy prior (`SQuAD cite 0% (27h) → 46% (1h)`). |
| **UTF-8 State-Machine Generation Mask** | [`_utf8_valid_next_token_mask`](../src/coregrad/model/hnet.py#L753) | [Ch. 10.2](STUDY_GUIDE.md#102-why-fixed-stride-byte-compression-fails--and-how-h-net-solves-it) | Guarantees 100% structurally valid multi-byte UTF-8 sequences during sampling at zero training cost (even though `coregrad-75m-byte` already emits 100% valid UTF-8 organically). |

---

## 3. How We Built `coregrad-75m-byte v1.0` (Reproducible Recipe)

Every stage below runs on **one 12 GB RTX 4070 Ti** using **100% public open data** (`~6.0–7.2 GB` peak VRAM):

| Stage | Goal & Command Summary | Data / Budget | Wall-Clock | Key Measured Outcome |
| :--- | :--- | :--- | :---: | :--- |
| **Stage 0** | Empirical capacity scaling grid (`14M/26M/55M` × `K ∈ {1, 2, 4}`) via [`fit_multilingual_scaling.py`](../scripts/fit_multilingual_scaling.py) | `150 MB`/lang | ~4 hrs (9 runs) | Measured $\gamma_{\text{same}} \approx 0.0\text{–}0.15$, $\gamma_{\text{script}} \approx 0.35$; right-sized flagship to **`75M` (`d=896`)**. |
| **Stage 1A** | Pack 12-domain public UTF-8 shards ([`prepare_multilingual_byte_shards.py`](../scripts/prepare_multilingual_byte_shards.py)) → train flat WSD plateau (`L=4,096 B`) | `4.00 GB` (`7,629` steps) | `13.4 hrs` (`82.2k B/s`) | `mean_bpb = 1.1414` (`4k`) → `1.1272` (`8k` 0-shot), `10/10` valid UTF-8 across all 9 languages. |
| **Stage 1B** | Resume flat plateau `4.0 → 8.0 GB` with speed-neutral `--target-bits-per-chunk 5.8` | `+4.00 GB` (`7,629` steps) | `14.6 hrs` (`84.7k B/s`) | `mean_bpb = 1.1125` (`4k`), **`zh −0.077 BPB`**. Saved reusable `ckpt_8.0GB.pt`. |
| **Stage 2** | Native `L=8,192 B` 50/50 interleaved WSD cosine decay off `ckpt_8.0GB.pt` (`--init-optimizer --decay-only`) | `1.50 GB` (`2,861` steps) | `4.8 hrs` (`89.2k B/s`) | `mean_bpb = 1.0429` (`4k`) → `1.0230` (`8k`), `98.9%` Gate 2, `96.2%` `coregrad-DSL`, `9/9` live 9-lang tool calls. |
| **Stage 2 Polish (`v1.0`)** | Low-LR AdamW (`1e-4 → 1e-5`) 80% doc-ID-diverse SFT / 20% 12-domain replay (`--randomize-doc-ids --polish-upsample`) | `160 MB` (`305` steps) | `31.7 min` (`91.8k B/s`) | **`1.0177` `8k` BPB**, **`24%` greedy rep4**, **perfect `100%` Gate 2**, **`95.6%` DSL**, **`12.0%` GSM8K**, **`28.0%` SQuAD EM**, **`52.0%` unans. abstention**, **`46.0%` (`1h`) SQuAD cite**. |

```bash
# Exact Stage 2 Polish command (reproduces coregrad-75m-byte v1.0 from Stage 2):
uv run python scripts/prepare_multilingual_sft.py \
  --out-dir data/phase5_byte/sft_polish --randomize-doc-ids --polish-upsample --seed 5309

TRITON_DEFAULT_FP_FUSION=1 uv run python scripts/train_byte.py \
  --model-config configs/model_75m_hnet_v2_conv.yaml \
  --run-name coregrad_75m_byte_9lang_stage2_polish \
  --group coregrad_75m_byte_9lang \
  --init-from runs/coregrad_75m_byte_9lang_stage2_interleaved/latest.pt \
  --shards-dir data/multilingual_stage1 \
  --mixture "en=0.14,code=0.15,finemath=0.10,cosmo=0.10,de=0.07,fr=0.07,bo=0.07,la=0.06,grc=0.06,ar=0.06,sa=0.06,zh=0.06" \
  --interleave-sft-jsonl data/phase5_byte/sft_polish/train.jsonl \
  --interleave-ratio 0.80 \
  --seq-len 8192 --micro-batch 1 --grad-accum 64 --total-bytes 160000000 \
  --optimizer adamw --peak-lr 1.0e-4 --min-lr 1.0e-5 --weight-decay 0.05 \
  --warmup-fraction 0.08 --decay-fraction 0.92 \
  --target-bits-per-chunk 5.8 --compile-blocks --multilingual-probes
```

---

## 4. "Bring Your Own Languages" Guide (Training on a Custom Base-Language Set)

Because `coregrad-Byte` has **no fixed BPE tokenizer**, swapping in *any* combination of Unicode languages (e.g., Polish, Japanese, Korean, Finnish, Russian, Hebrew, Hindi, Swahili) requires **zero vocabulary changes**. You only touch **3 places**:

### Step 1 — Pick Your Model Capacity Using Our Empirical Scaling Law
From Stage 0 ([EXPERIMENTS.md §5.3](EXPERIMENTS.md)), same-script languages share capacity almost for free ($\gamma_{\text{same}} \approx 0.0\text{–}0.15$), while orthogonal writing scripts scale as $N^* \propto K_{\text{scripts}}^{\,0.35}$:

| Target Language Set | Recommended Config | Active Params | Peak VRAM (`L=4k/8k`) | Throughput (4070 Ti) |
| :--- | :--- | :---: | :---: | :---: |
| **1–3 same-script languages** (e.g., `EN+DE+PL`) | [`model_32m_hnet_v2_conv.yaml`](../configs/model_32m_hnet_v2_conv.yaml) | `25.5M` | `5.6 GB` | `~200k B/s` |
| **4–6 languages across 3–4 scripts** (e.g., `EN+RU+AR+JA`) | [`model_57m_hnet_v2_conv.yaml`](../configs/model_57m_hnet_v2_conv.yaml) | `54.5M` | `5.3 GB` | `~117k B/s` |
| **7–12 languages across 5–8 scripts** (flagship default) | [`model_75m_hnet_v2_conv.yaml`](../configs/model_75m_hnet_v2_conv.yaml) | `74.5M` | `6.5–7.2 GB` | `~85–92k B/s` |

### Step 2 — Stream Public `FineWeb-2` Shards for Your Languages
Edit the language map in [`scripts/prepare_multilingual_byte_shards.py`](../scripts/prepare_multilingual_byte_shards.py) (or pass `--langs`) with any valid [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) `{iso639-3}_{Script}` subset code (e.g., `pol_Latn`, `jpn_Jpan`, `kor_Hang`, `rus_Cyrl`, `hin_Deva`, `ell_Grek`, `heb_Hebr`, `swh_Latn`), keeping our 3 shared reasoning anchors (`code`, `finemath`, `cosmo` at `~30–35%` combined weight so `coregrad-DSL` and structured reasoning stay sharp):

```bash
# Example: build a custom EN + PL + JA + RU + reasoning shard directory
uv run python scripts/prepare_multilingual_byte_shards.py \
  --out-dir data/my_custom_langs \
  --langs pol_Latn,jpn_Jpan,rus_Cyrl \
  --train-mb 500 --val-mb 10
```

*(Tip: for runs `> 8 GB`, use `--train-mb 1000` per language so pretraining stays near `~1–1.5` epochs of fresh prose.)*

### Step 3 — Add Localized Tool/RAG Templates for Your New Languages
In [`scripts/prepare_multilingual_sft.py`](../scripts/prepare_multilingual_sft.py#L27), add an entry to `_LANG_TEMPLATES` for each new language (`arith`, `range`, `solve`, `ans`, `search_q`, `search_doc`, `search_ans`, `abstain_q`, `abstain_ans`, `attr`). All tool invocations (`calc(...)`, `coregrad-DSL`, `search(...)`) remain universal ASCII — only the user prompt, retrieved document snippet, and cited answer are localized. Then generate your Stage 2 SFT dataset with doc-ID randomization enabled from the start:

```bash
uv run python scripts/prepare_multilingual_sft.py \
  --out-dir data/my_custom_langs/sft \
  --randomize-doc-ids --seed 5401
```

### Step 4 — Train (From Scratch OR Continually From `coregrad-75m-byte v1.0`)
- **Option A — Train a Custom Core From Scratch:**
  1. **Plateau (`L=4,096 B`, `decay_fraction=0.0`, `target_bits=5.8`):** Run [`scripts/train_byte.py`](../scripts/train_byte.py) with `--shards-dir data/my_custom_langs` and your `--mixture "en=0.18,code=0.15,finemath=0.10,cosmo=0.10,pl=0.16,ja=0.16,ru=0.15"`.
  2. **Interleaved Decay (`L=8,192 B`, `--init-from ... --init-optimizer --decay-only`):** Mix 50% multilingual replay + 50% `--interleave-sft-jsonl data/my_custom_langs/sft/train.jsonl` for `1.5 GB`.
  3. **Optional `30-min` Polish:** Run `305` low-LR AdamW steps at `80%` SFT / `20%` replay.
- **Option B — Add a New Language or Private Corpus *Without* Starting Over:**
  Branch directly off `runs/coregrad_75m_byte_9lang_stage2_polish/latest.pt` (`--init-from`) with an interleaved continual mix (e.g., `40%` new language/corpus + `30%` anchor replay + `30%` SFT at low LR `1e-4 → 1e-5`). Stage 3.3 automates this workflow for local Markdown corpora.

---

## 5. Where to Go Next
- **Theory & Derivations:** Read [`docs/STUDY_GUIDE.md`](STUDY_GUIDE.md) (especially Chapters 4, 5, 6, 7, and 10).
- **All Controlled Ablations:** See [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) (§1–§5.6).
- **`coregrad-DSL` Grammar & Sandbox:** See [`docs/DSL_REFERENCE.md`](DSL_REFERENCE.md).
- **Query Your Own Markdown Libraries:** See [`docs/LOCAL_RESEARCH_GUIDE.md`](LOCAL_RESEARCH_GUIDE.md).
