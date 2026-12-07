# Research Experiments & Empirical Findings

This document records controlled, falsifiable experiments conducted in **Phase 4** of `coregrad`. Every claim is backed by held-out metrics, explicit negative controls, and reproducible scripts under [`scripts/`](../scripts/).

---

## 1. Phase 4B — Latent Memory Bridge (Peripheral Latent Memory vs. Text Tools)

**Research Question:** Can a compact 125M-parameter cognitive core (`coregrad-125m`) query and read an external document store directly in **latent space** — bypassing text-token prompt prefill — and how do three distinct latent-memory mechanisms compare under a strict causal control?

**Evaluation Protocol (Locked, Held-Out SQuAD v2 Validation):**
- **Dataset:** 500 held-out answerable SQuAD v2 validation questions across 406–417 unique Wikipedia passages (strictly disjoint from the 8,000–20,000 training questions).
- **Mandatory Causal Control (`OFF` vs. `SHUFFLED` vs. `MATCHED`):**
  - `OFF`: Memory disabled (`memory=None`) — measures pure parametric baseline.
  - `SHUFFLED`: $k$ *wrong* passages injected into latent memory — exposes any content-blind format-adaptation shortcut.
  - `MATCHED`: Gold passage + $(k-1)$ random distractors injected into latent memory (**zero passage text tokens in the prompt**).
  - **Pass rule:** Genuine factual transfer requires `MATCHED` to substantially beat `SHUFFLED` ($\Delta_{\text{causal}} = \text{BPB}_{\text{MATCHED}} - \text{BPB}_{\text{SHUFFLED}} \ll 0$ and higher Exact Match / Token-F1), not merely beat `OFF`.

### 1.1 Mechanism 1: Learned Latent Query Head (Test 4 — **PASS**)

Can a frozen `coregrad-125m` generate dense retrieval queries directly from an internal hidden state $h_\ell$ — emitting **zero search tokens** — and retrieve the right passage from an `EmbeddingGemma 2` (768d) index?

We swept a lightweight 2-layer MLP (`LatentQueryHead` in [`memory_bridge.py`](../src/pyrenoia/model/memory_bridge.py), trained in **18.8s** via symmetric InfoNCE + cosine loss on 8,000 train questions) across 6 depths of frozen `coregrad_125m_base` ([`run_phase4b_query_head.py`](../scripts/run_phase4b_query_head.py)):

| Query Source | Search Tokens Generated | R@1 | R@3 | R@5 | R@10 | % of EG2 R@5 |
|---|---:|---:|---:|---:|---:|---:|
| **Upper bound:** `google/embeddinggemma-2` text query | N/A (external encoder) | 84.0% | 94.0% | 96.4% | 98.4% | 100.0% |
| **Sparse baseline:** BM25 text query | N/A (lexical) | 85.4% | 94.2% | 96.2% | 97.8% | 99.8% |
| Frozen `coregrad-125m` Layer 3 / 18 | **0** | 31.6% | 53.6% | 63.6% | 77.6% | 66.0% |
| Frozen `coregrad-125m` Layer 6 / 18 | **0** | 36.2% | 59.6% | 68.2% | 79.8% | 70.7% |
| Frozen `coregrad-125m` Layer 9 / 18 | **0** | 42.2% | 63.8% | 71.2% | 80.4% | 73.9% |
| Frozen `coregrad-125m` Layer 12 / 18 | **0** | 46.2% | 65.0% | 75.0% | 84.4% | 77.8% |
| Frozen `coregrad-125m` Layer 15 / 18 | **0** | 46.4% | 68.6% | 76.2% | 88.4% | 79.0% |
| **Frozen `coregrad-125m` Layer 18 / 18** | **0** | **49.6%** | **71.4%** | **79.8%** | **88.8%** | **82.8%** |

**Key Takeaway:** Semantic alignment with `EmbeddingGemma 2` emerges **monotonically all the way to layer 18/18**, reaching **82.8% of `EmbeddingGemma 2`'s R@5** (`88.8% R@10`) from a frozen 125M base model without generating a single search token.

---

### 1.2 Mechanism 2: Retrofitted Zero-Init Gated Cross-Attention (Tests 1–3 — **Falsified at Small Scale**)

We bolted zero-initialized `GatedCrossAttention` layers (`x = x + tanh(α) · CrossAttn(x, mem)`, initialized at `α = 0` for exact step-0 identity) onto layers `(9, 12, 15)` of `coregrad_125m_base` ([`run_phase4b_bridge.py`](../scripts/run_phase4b_bridge.py)) and tested **five configurations** spanning passage compression and base-model co-adaptation on 20,000 SQuAD v2 QA pairs (12,618 unique passages):

1. **Variant A (`embeddinggemma`, frozen):** 1 `EmbeddingGemma 2` (768d) vector per passage → 4 learned slots (10.62M trainable params, 1,200 steps).
2. **Variant B (`retro`, frozen):** 8 average-pooled latent tokens per passage from frozen bottom 6 layers (5.31M trainable params, 1,200 steps).
3. **Variant C1 (`retro_tokens`, frozen):** Full unpooled layer-6 hidden states (up to 160 tokens/passage with `memory_mask`, zero pooling loss, 5.31M trainable params, 1,600 steps).
4. **Variant C2 (`retro_tokens_coadapt`):** Unpooled layer-6 states + unfrozen upper blocks 9–17 (`lr = 5e-5`) + `20%` memory dropout so the decoder owns QA formatting (61.95M trainable params, 1,600 steps).
5. **Variant A2 (`embeddinggemma_coadapt`):** 1-vector `EmbeddingGemma 2` + unfrozen upper blocks 9–17 + `20%` memory dropout (67.26M trainable params, 1,600 steps).

| Configuration | Trainable Params | `OFF` BPB | `SHUFFLED k=4` BPB / EM / F1 | `MATCHED k=1` BPB / EM / F1 | `MATCHED k=4` BPB / EM / F1 | `MATCHED k=20` BPB / EM / F1 | Causal $\Delta_{\text{BPB}}$ (`k=1 − SHUF`) |
|---|---:|---:|---|---|---|---|---:|
| **Text-in-Prompt Upper Bound** (base, 0 training) | 0M | 1.8324 | — | **1.1222 / 20.8% / 9.7%** | — | — | — |
| Variant A: 1-vec EG2 (frozen) | 10.62M | 1.8324 | 1.2544 / 2.5% / 12.3% | 1.2548 / 2.5% / 11.9% | 1.2544 / 2.5% / 12.3% | 1.2549 / 2.5% / 11.9% | `+0.0004` |
| Variant B: 8-slot RETRO (frozen) | 5.31M | 1.8324 | 1.2689 / 2.5% / 10.5% | 1.2753 / 2.5% / 10.2% | 1.2694 / 2.5% / 10.5% | 1.2695 / 2.5% / 10.5% | `+0.0064` |
| Variant C1: Unpooled Layer-6 (frozen) | 5.31M | 1.8324 | 1.2483 / 2.5% / 11.7% | 1.2481 / 2.5% / 11.4% | 1.2485 / 2.5% / 11.3% | 1.2484 / 2.5% / 11.4% | `-0.0002` |
| Variant C2: Unpooled Layer-6 (co-adapt 9–17) | 61.95M | 1.2382 | 1.2312 / 2.5% / 12.0% | 1.2310 / 2.5% / 12.0% | 1.2311 / 2.5% / 12.2% | 1.2311 / 2.5% / 12.0% | `-0.0002` |
| Variant A2: 1-vec EG2 (co-adapt 9–17) | 67.26M | 1.2408 | 1.2285 / 2.5% / 11.5% | 1.2282 / 2.5% / 11.3% | 1.2283 / 2.5% / 11.8% | 1.2284 / 2.5% / 11.5% | `-0.0003` |

**Why the `SHUFFLED` Control Was Critical:**
- Looking only at `OFF → MATCHED` (`1.8324 → 1.2544 BPB`, F1 `5.3% → 12.3%`) would have falsely declared a huge win — when in reality `SHUFFLED` achieved the **exact same score** (`Δ_causal ≈ 0.000`). The zero-init cross-attention adapters learned a **content-blind QA-format bias**, not factual retrieval.
- **Root Cause (Mechanistic Bottleneck):** Even after removing pooling completely (`retro_tokens`) and co-adapting layers 9–17 (`retro_tokens_coadapt`), randomly initialized cross-attention has **no pretrained induction/copy circuits**. On a small supervised QA budget (~100k answer tokens — 60,000× smaller than pretraining), `Q/K/V/O` cross-attention starts with uniform attention over 160–640 tokens and stalls at a bilinear saddle point, whereas RETRO trains cross-attention over billions of autoregressive continuation tokens.

---

### 1.3 Mechanism 3: Independent Precomputed GQA KV-Bank Injection (TurboRAG / CAG — **STRONG PASS, Zero Training**)

If the bottleneck in Mechanism 2 is the absence of pretrained induction/copy circuits in freshly initialized cross-attention, **what happens when we inject independently precomputed latent memory directly into `coregrad-125m`'s existing 6B-token self-attention heads?**

We implemented `encode_kv_passage` and `forward_with_kv_bank` ([`memory_bridge.py`](../src/pyrenoia/model/memory_bridge.py), [`run_phase4b_kv_memory.py`](../scripts/run_phase4b_kv_memory.py)):
- **Offline (once per indexed passage):** Run each passage *independently* (zero cross-passage attention) and cache its post-norm, **pre-RoPE** GQA `(K_raw, V)` tensors across all 18 layers. Thanks to `coregrad-125m`'s GQA (4 KV heads vs. 12 Q heads), each passage averages **2.93 MB in BF16** (~163 tokens; 3× smaller than standard MHA) and **406 passages encode in 3.5s** on an RTX 4070 Ti.
- **Online (query time, zero training & zero passage prefill):** Concatenate the $k$ retrieved passages' cached `(K_raw, V)` tensors (keeping `<|bos|>` only on the first passage), apply contiguous RoPE positions `[0, M)`, and run only the short question at positions `[M, M+Q)`.
- **Exact identity verified:** Unit test `test_kv_bank_matches_exact_full_text_prefill` confirms single-passage KV injection matches full joint text prefill to `atol=1e-5`.

Evaluated on the **exact same 500 held-out SQuAD v2 validation questions** with **zero additional training**:

#### A. `coregrad_125m_base` (Gate 1 Base Checkpoint)
| Condition | Answer NLL | Answer BPB | Exact Match | Token-F1 | Causal $\Delta_{\text{BPB}}$ (`MATCHED − SHUF`) |
|---|---:|---:|---:|---:|---:|
| `OFF` (no memory) | 4.1444 | 1.8288 | 1.7% | 6.4% | — |
| `kv_shuffled_k1` (1 wrong KV bank) | 4.3157 | 1.9044 | 0.8% | 5.4% | — |
| **`kv_matched_k1`** (1 gold KV bank) | **2.5857** | **1.1410** | **20.0%** | **12.5%** | **`−0.7634` (25× EM)** |
| `kv_shuffled_k4` (4 wrong KV banks) | 4.3124 | 1.9029 | 0.8% | 5.1% | — |
| **`kv_matched_k4`** (4 independent KV banks, ~650 tok) | **2.8383** | **1.2524** | **9.2%** | **8.3%** | **`−0.6505` (11.5× EM)** |
| `kv_shuffled_k8` (8 wrong KV banks) | 4.2995 | 1.8973 | 0.8% | 5.1% | — |
| **`kv_matched_k8`** (8 independent KV banks, ~1,300 tok) | **3.3038** | **1.4579** | **6.7%** | **6.2%** | **`−0.4394` (8.4× EM)** |
| *Reference: `joint_text_k4` (full text re-prefill)* | *2.7445* | *1.2111* | *15.8%* | *9.8%* | *upper bound* |

#### B. `coregrad_125m_sft_v2` (Gate 2 Tool-Use SFT Checkpoint)
| Condition | Answer NLL | Answer BPB | Exact Match | Token-F1 | Causal $\Delta_{\text{BPB}}$ (`MATCHED − SHUF`) |
|---|---:|---:|---:|---:|---:|
| `OFF` (no memory) | 4.6139 | 2.0360 | 3.3% | 8.3% | — |
| `kv_shuffled_k1` (1 wrong KV bank) | 4.5825 | 2.0221 | 1.7% | 5.8% | — |
| **`kv_matched_k1`** (1 gold KV bank) | **2.6001** | **1.1473** | **20.0%** | **13.9%** | **`−0.8748` (12× EM)** |
| `kv_shuffled_k4` (4 wrong KV banks) | 4.6146 | 2.0363 | 2.5% | 5.3% | — |
| **`kv_matched_k4`** (4 independent KV banks, ~650 tok) | **2.8384** | **1.2525** | **12.5%** | **9.6%** | **`−0.7838` (5× EM)** |
| `kv_shuffled_k8` (8 wrong KV banks) | 4.6175 | 2.0376 | 1.7% | 5.6% | — |
| **`kv_matched_k8`** (8 independent KV banks, ~1,300 tok) | **3.4325** | **1.5146** | **6.7%** | **8.6%** | **`−0.5230` (3.9× EM)** |
| *Reference: `joint_text_k4` (full text re-prefill)* | *2.7585* | *1.2173* | *14.2%* | *9.0%* | *upper bound* |

### 1.4 Phase 4B Architectural Verdict

Combining **Mechanism 1 (`LatentQueryHead` at Layer 18)** with **Mechanism 3 (Independent Precomputed GQA KV-Bank Injection)** gives a compact 125M model a working, falsifiably verified **Latent Memory Bridge** without 100B-token RETRO pretraining:
1. **Latent Querying works out-of-the-box:** Layer 18 hidden states reach **82.8% of `EmbeddingGemma 2`'s R@5** (`88.8% R@10`) with **zero generated search tokens** and 18.8s of adapter training.
2. **Retrofitted Cross-Attention fails at small fine-tuning budgets:** Without billions of continuation tokens to build cross-attention copy circuits, `GatedCrossAttention` collapses to format adaptation (`Δ_causal ≈ 0.000`).
3. **Precomputed GQA KV-Bank Injection succeeds with zero training:** Reusing `coregrad-125m`'s pretrained self-attention induction heads achieves **`Δ = −0.78 BPB`** at `k=4` on `sft_v2`, recovering **88% of full joint text-in-prompt EM (`12.5%` vs. `14.2%`) and beating joint Token-F1 (`9.6%` vs. `9.0%`)** with independently encoded passages and zero query-time passage prefill.
4. **Recommended System Architecture ("Peripheral + Foveal"):** Use **Latent Query Head + GQA KV-Bank Injection** for low-latency peripheral background context over cached library passages, and retain **explicit tools (`search`, `read`, `calc`)** whenever exact verifiable citations, multi-hop synthesis, or arithmetic are required.

---

## 2. Phase 4A — Gate 3: Essentializing the Cognitive Core (Dense vs. Looped Scaling & Logic Depth)

**Research Question:** How small can a cognitive core shrink before tool orchestration, grounded citation, abstention, and multi-step formal deduction break down — and can **weight-shared Looped/Recursive Transformers** recover dense capacity at ~26M parameters?

**Locked Comparability Controls:**
- All compressed models (`45m`, `25m-dense`, `25m-looped12`, `25m-looped14`) share the **exact same 16,384 BPE tokenizer, 1.5B-token pretraining budget, data mixture, `seed=1337` batch order, Muon + WSD schedule, and SFT v2 dataset (`data/phase3/sft/train.jsonl`)**.
- All five models (including the 6.0B-token `125m` reference) are evaluated identically on:
  1. **Gate 1 Base Eval:** 4-domain validation BPB, grammar minimal pairs, and 4-way completions.
  2. **Locked Gate 2 Suite ([`eval_gate2.py`](../scripts/eval_gate2.py)):** 100 multi-step `calc`, 90 1–2 hop fictional retrieval + citations, 30 abstention tasks.
  3. **Locked OOD Suite ([`eval_ood.py`](../scripts/eval_ood.py)):** 50 held-out SQuAD v2 answerable + 50 unanswerable traps + 50 GSM8K test + 4 no-tool chat prompts.
  4. **Procedural Multi-Step Syllogism & Horn-Clause Depth Probe ([`run_logic_depth_probe.py`](../scripts/run_logic_depth_probe.py)):** Train on depths `2–5`, evaluate strictly OOD on depths `6, 8, 10, 12` over disjoint fictional vocabularies with zero keyword shortcuts.

### 2.1 Six-Model Parameter, Compute & Capability Pareto Table

*(All 1.5B-token Base Val BPB numbers verified on identical 131,072-token/domain validation windows via [`eval_model.py`](../scripts/eval_model.py).)*

| Metric | `125m` (Ref.) | `45m-dense` | **`45m-looped14`** | `25m-dense` | `25m-looped12` | `25m-looped14` |
|---|---:|---:|---:|---:|---:|---:|
| **Total / Non-Emb Params** | 125.86M / 113.28M | 43.79M / 35.40M | **45.04M / 32.46M** | 25.18M / 18.89M | 26.09M / 17.70M | 26.09M / 17.70M |
| **BF16 Weight Size** | ~252 MB | ~88 MB | **~90 MB** | ~50 MB | ~52 MB | ~52 MB |
| **Architecture (`d`, layers)** | `d=768`, 18 dense | `d=512`, 12 dense | **`d=768`, `1+4×3+1`** | `d=384`, 12 dense | `d=512`, `6×2` | `d=512`, `1+4×3+1` |
| **Pretrain Tokens** | 6.0B | 1.5B | **1.5B** | 1.5B | 1.5B | 1.5B |
| **Train tok/s · VRAM (mb)** | 52.6k · 6.9G (4) | 131.3k · 6.0G (8) | **72.7k · 4.3G (4)** | 188.5k · 4.6G (8) | 130.5k · 5.6G (8) | 114.2k · 6.3G (8) |
| **Base Val Mean BPB** | 0.7371 | 0.8609 | **0.8402 (`−0.0207`)** | 0.9018 | 0.8860 | **0.8778 (`−0.0240`)** |
| **Base Greedy 4-gram Rep.** | — | 19.2% | 51.7% | 28.4% | 34.7% | 65.0% |
| **SFT v2 Best Val Loss** | — | 1.1315 | **1.0515 (`−0.0800`)** | 1.2024 | 1.1688 | **1.1514 (`−0.0510`)** |
| **Gate 2:** Tool syntax | 100.0% | 100.0% | **100.0% (372/372)** | 100.0% | 100.0% | 100.0% |
| **Gate 2:** Multi-step `calc` | 100.0% | 98.0% | **99.0% (99/100)** | 99.0% | 98.0% | 98.0% |
| **Gate 2:** 1–2 hop retrieval | 94.4% | **98.9%** | **97.8% (88/90)** | 87.8% | 88.9% | 86.7% |
| **Gate 2:** Citation (halluc.) | 96.7% (0) | **100.0% (0)** | **97.8% (0)** | 95.6% (0) | 91.1% (0) | 94.4% (0) |
| **Gate 2:** Clear abstention | 100.0% | 100.0% | **100.0% (30/30)** | 100.0% | 100.0% | 100.0% |
| **OOD:** Chat no-tool routing | 100.0% (4/4) | 100.0% (4/4) | **100.0% (4/4)** | 100.0% (4/4) | 75.0% (3/4) | 100.0% (4/4) |
| **OOD:** SQuAD v2 target cite | 80.0% (0) | **84.0% (0)** | 62.0% (0) | 56.0% (0) | 54.0% (0) | 60.0% (0) |
| **OOD:** SQuAD v2 span EM | 24.0% | 18.0% | **28.0% (+4% vs 125m!)** | 10.0% | 14.0% | 14.0% |
| **OOD:** SQuAD v2 unans. abst. | 14.0% | 14.0% | 12.0% | 12.0% | 2.0% | 10.0% |
| **OOD:** GSM8K EM / syntax | 4.0% / 100% | 4.0% / 100% | **6.0% (3/50) / 100%** | 4.0% / 100% | 2.0% / 100% | **10.0% (5/50) / 100%** |

**Key Architectural Findings:**
1. **Tool orchestration survives cleanly down to 25M (~50 MB):** Every model down to `25.18M` achieves **100.0% valid tool syntax**, **98–99% multi-step `calc`**, **86.7–98.9% multi-hop retrieval** with **0 hallucinated citations**, and **100.0% clear abstention**. Gate 3's `≤ 35M` target (≥ 85% of `125M` reference) is comfortably surpassed by all three ~25M cores (91–94% of `125M`'s retrieval score).
2. **`1+4×3+1` looping scales cleanly from 25M to 45M (`−0.021` to `−0.024` BPB at BOTH scales!):**
   - At **~25M:** `looped14` beats `25m-dense` by **`−0.0240` Base BPB** (`0.9018 → 0.8778`), **`−0.0510` SFT val loss** (`1.2024 → 1.1514`), and `+4.0%` OOD SQuAD EM (`10% → 14%`).
   - At **~45M:** `45m-looped14` (`45.04M`, ~90 MB BF16, 1.5B tok) beats `45m-dense` across **all 4 pretraining domains** (`−0.0207` Base BPB: `0.8609 → 0.8402`), slashes SFT val loss by **`−0.0800`** (`1.1315 → 1.0515`), hits **`97.8%` Gate 2 retrieval / `99%` calc / `100%` syntax & abstention**, and achieves **`28.0%` OOD SQuAD v2 exact span EM** — **beating `coregrad-125m` (`24.0%`) at 2.8× fewer parameters and 4× fewer pretraining tokens!** *(Its one OOD SFT lag — `62%` vs `84%` unprompted OOD citation rate despite `0` hallucinations — is the exact margin GRPO v2 lifted by `+13%` on `125m`.)*
3. **Prelude + Recurrent Core + Coda (`1+4×3+1`) clearly outperforms unguarded `6×2` looping:** At `26.09M`, `looped14` shows ~2.5× calmer gradients (`gn ~0.13` vs `0.30`) and heals `looped12`'s chat-routing and abstention drops (`100%` chat routing, `10%` vs `2%` unanswerable abstention).
4. **Honest Tradeoffs of Simple Looping (Motivating Phase 5):**
   - **Compute:** `45m-looped14` runs at `72.7k tok/s` (~1.4× faster than `125m`, ~1.8× slower than `45m-dense`).
   - **Greedy Base Repetition:** Both `25m-looped14` (`65.0%`) and `45m-looped14` (`51.7%`) show higher greedy (`T=0`) 4-gram repetition on open-ended base prompts than dense peers (`28.4%` / `19.2%`) due to sharper induction/copy attractors across unguarded loops — directly motivating **outer GRU-gated depth-RNN + prelude input re-injection** in Phase 5.

---

### 2.2 Multi-Step Syllogism & Horn-Clause Depth Generalization (`D = 2..12`)

To test how deeply tiny dense vs. looped cores can execute formal rules with **zero world-knowledge shortcuts**, we trained a lightweight 600-step probe ([`run_logic_depth_probe.py`](../scripts/run_logic_depth_probe.py)) from each model's `sft_v2/best.pt` on procedural rule chains of depths `D ∈ {2, 3, 4, 5}` ([`logic_gen.py`](../src/pyrenoia/synthetic/logic_gen.py), balanced across positive syllogisms, exclusion chains, reversed-implication `Unknown` traps, and conjunctive Horn rules — with distractor negation and conjunctive rules injected into *every* task to eliminate surface keyword shortcuts). We then evaluated on **strictly disjoint fictional vocabularies** across both in-distribution (`2, 4, 5`) and out-of-distribution (`6, 8, 10, 12`) depths (`40` tasks/depth):

#### A. `--mode direct` (Zero Scratchpad Tokens — Pure Latent Reasoning Depth)
| Model | Params | Eff. Layers | Mean ID (`d2,4,5`) | **Mean OOD (`d6–12`)** | `d2` | `d4` | `d5` | `d6` | `d8` | `d10` | **`d12`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `coregrad-125m` | 125.9M | 18 | 90.0% | **78.1%** | 100.0% | 90.0% | 80.0% | 82.5% | 80.0% | 80.0% | 70.0% |
| `coregrad-45m-dense` | 43.8M | 12 | 81.7% | 76.9% | 87.5% | 80.0% | 77.5% | 77.5% | 77.5% | 77.5% | **75.0%** |
| **`coregrad-45m-looped14`** | **45.0M** | **14** | **88.3% (`+6.6%`)** | **77.5% (`+0.6%`)** | 95.0% | 87.5% | 82.5% | 82.5% | 77.5% | 77.5% | 72.5% |
| `coregrad-25m-dense` | 25.2M | 12 | 86.7% | 70.0% | 92.5% | 82.5% | 85.0% | 77.5% | 70.0% | 70.0% | 62.5% |
| **`coregrad-25m-looped12`** | **26.1M** | **12** | **90.8%** | **76.2% (`+6.2%`)** | 100.0% | 85.0% | 87.5% | 87.5% | 75.0% | 70.0% | 72.5% |
| **`coregrad-25m-looped14`** | **26.1M** | **14** | 80.0% | **75.6% (`+5.6%`)** | 92.5% | 77.5% | 70.0% | 77.5% | 72.5% | 77.5% | **75.0%** |

#### B. `--mode cot` (Explicit `<|think|>` Proof Trace over Unseen Multi-Subword Fictional Predicates)
| Model | Params | Eff. Layers | Mean ID (`d2,4,5`) | Mean OOD (`d6–12`) | `d2` | `d4` | `d5` | `d6` | `d8` | `d10` | `d12` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `coregrad-125m` | 125.9M | 18 | 55.0% | 35.6% | 75.0% | 55.0% | 35.0% | 42.5% | 45.0% | 35.0% | 20.0% |
| `coregrad-45m-dense` | 43.8M | 12 | **57.5%** | 33.1% | 62.5% | 52.5% | 57.5% | 50.0% | 32.5% | 30.0% | 20.0% |
| **`coregrad-45m-looped14`** | **45.0M** | **14** | 42.5% | **35.0%** | 55.0% | 47.5% | 25.0% | 50.0% | 40.0% | 25.0% | 25.0% |
| `coregrad-25m-dense` | 25.2M | 12 | 49.2% | 33.1% | 67.5% | 50.0% | 30.0% | 47.5% | 32.5% | 35.0% | 17.5% |
| `coregrad-25m-looped12` | 26.1M | 12 | 42.5% | 25.6% | 60.0% | 32.5% | 35.0% | 32.5% | 22.5% | 32.5% | 15.0% |
| **`coregrad-25m-looped14`** | **26.1M** | **14** | 38.3% | **37.5%** | 55.0% | 32.5% | 27.5% | 37.5% | **45.0%** | 32.5% | **35.0%** |

**Three Crisp Empirical Lessons from the Logic-Depth Probe:**
1. **Weight-shared looping wins cleanly on OOD latent depth (`direct`):** Both `25m-looped12` (`76.2%` OOD, `72.5%` at `d12`) and `25m-looped14` (`75.6%` OOD, `75.0%` at `d12`) beat iso-parameter `25m-dense` (`70.0%` OOD, `62.5%` at `d12`) by **`+5.6%` to `+12.5%`** on chains up to 2.4× deeper than training — matching `45m` (`76.9%` OOD, `75.0%` at `d12`) at 40% fewer parameters.
2. **Real failure mode in `direct` vs. `cot`:** In `direct` mode, detecting a *single reversed implication arrow* (`syllogism_unknown`, affirming-the-consequent trap) degrades from `100%` at `d2` to `10–40%` by `d8–12` across all models. In `cot` mode, models *do* explicitly diagnose affirming-the-consequent fallacies on unseen words (`40–70%` accuracy on `syllogism_unknown` even at `d8–12`!) — proving the scratchpad unlocks sharper fallacy detection.
3. **Why `cot` trailed `direct` on long unseen chains (classic $p^D$ BPE drift):** Inspecting generated traces shows that overfitting 600 steps to only 32 training fictional predicates (`loss ≈ 0.0004–0.001`) hurts exact verbatim copying of *unseen multi-subword nonsense words* (`quoril`, `brenvix`, `yaldor`). One drifted subword at Step 3 (`yaldor → triad`) derails Steps 4–12. Notably, **`25m-looped14`** suffered the least OOD collapse in `cot` mode (`37.5%` OOD, `35.0%` at `d12`, beating `125m`'s `20.0%` at `d12`). Expanding the training predicate pool (e.g., 500+ random pseudowords) or adding GRPO outcome rewards is a clear recipe to unlock near-100% OOD `cot` chaining.

### 2.3 Diagnosing & Curing the Looped Repetition Attractor (4-Way 300M-Token Ablation)

Inspecting raw generated text from our initial `25m-looped14` (`65.0%` greedy rep) and `45m-looped14` (`51.7%` greedy rep) runs revealed severe single-token stutter (`"# # # ..."`, `"closed closed ..."`, `"initial initial ..."`), even though global `grad_norm` stayed calm (`~0.13`) and validation BPB improved.

**Root-Cause Diagnosis (Two Coupled Bugs):**
1. **Scale-Invariance Gradient Paradox in Muon:** Pairing `muon_lr=0.02` with Moonlight's `0.2 * sqrt(max(m, n))` multiplier (instead of Keller Jordan's `sqrt(max(1, m / n))`) + weak Muon weight decay (`wd * 0.2`) inflated 2D weights to `||W||_F ≈ 600` (`wRMS ≈ 0.65`) and blew up residual norms to `||x|| ≈ 25,000–75,000` (`actRMS ≈ 1,500–2,700`). Because `Pre-RMSNorm` shrinks gradients as `1 / ||W||`, global `grad_norm` looked *calmer* while weights exploded.
2. **BF16 Underflow of `loop_emb`:** Adding a `~1.3`-norm `loop_emb` onto a `25,000`-norm residual stream (`ratio = 0.00006 < bf16 eps = 0.0078`) rounded `loop_emb` to **exact zero** in BFloat16 — leaving shared blocks completely blind to iteration index and amplifying copy attractors.

**Fixes Implemented & 4-Vital Early Warning Monitor (`f9bf44b`):**
- Corrected Muon aspect scaling to `sqrt(max(1, rows / cols))` with full `weight_decay`.
- Added scale-safe `loop_mode: rms_add` and an **Outer Gated Depth-RNN + Prelude Input Re-Injection** (`loop_mode: gru`: `s ← (1 - z)·s + z·Core(s_norm + W_in·silu([s_norm; e_0]) + loop_emb[k])`).
- Added live health vitals (`max_w_rms`, `max_layer_gn`, `act_rms`, `max_logit`, `rep4_t0`, `rep4_t07`, `loop_cos`, `loop_gate_mean`) to [`trainer.py`](../src/pyrenoia/train/trainer.py) and [`monitor.py`](../src/pyrenoia/train/monitor.py).

Controlled 4-way comparison at **300M tokens** (`seed=1337`, identical data stream & fixed Muon):

| Metric (`300M` tokens) | Run A: `25m-dense` (`25.2M`, 12d) | Run B: `25m-looped14-clean` (`26.1M`, `1+4×3+1`, `rms_add`) | Run C: `25m-looped14-gru` (`27.1M`, `1+4×3+1`, `gru`) | **Run D: `32m-looped16-gru` (`33.0M`, `2+4×3+2`, `gru`)** |
|---|---:|---:|---:|---:|
| **Val Mean BPB** | `1.0093` | `0.9904` (`−0.0189`) | `0.9726` (`−0.0367`) | **`0.9634` (`−0.0459`)** |
| `cosmo` / `code` BPB | `0.811` / `0.815` | `0.793` / `0.796` | `0.778` / `0.772` | **`0.768` / `0.767`** |
| `finemath` / `edu-en` BPB | `1.173` / `1.239` | `1.152` / `1.220` | `1.133` / `1.207` | **`1.121` / `1.197`** |
| **Grammar / 4-Way** | `68.8%` / `41.7%` | `87.5%` / **`45.8%`** | `84.4%` / `37.5%` | **`87.5%`** / `37.5%` |
| **Max Weight RMS (`wRMS`)** | `0.112` | `0.095` | `0.082` | **`0.078`** *(healthy!)* |
| **Residual `actRMS` / `maxLogit`** | `8.3` / `21.3` | `9.8` / `20.8` | **`5.8`** / `20.8` | **`6.6`** / `21.8` |
| **Loop Cos Sim (`L1 → L2`)** | — | `0.934` | **`0.881`** | **`0.886`** |
| **GRU Gate Mean** | — | — | `0.75` | `0.73` |
| **Sampled `T=0.7` 4-gram Rep.** | `36.5%` | `22.4%` | `24.0%` | **`18.0%` (½ of dense!)** |
| **Single-token stutter?** | Mild | **None** | **None** | **None** |
| **Train tok/s · VRAM** | `188.4k` · `4.6 GB` | `114.3k` · `6.3 GB` | `106.0k` · `6.9 GB` | `94.7k` · `7.6 GB` |

**Verdict:** Fixed Muon scaling + `rms_add` completely eliminated the `~2,700` activation explosion and single-token stutter. Adding the **Outer GRU Depth-RNN + Prelude Re-Injection** doubled the BPB gain (`−0.0189 → −0.0367` BPB) and broke inter-loop collapse (`loop_cos: 0.934 → 0.881`), while expanding the interface to **Huginn-style `2` prelude + `4×3` + `2` coda (`33.0M`)** pushed BPB to **`0.9634`** (`−0.0459` vs dense) and halved sampled `T=0.7` repetition (`36.5% → 18.0%`) — establishing **`2+4×3+2` + Outer GRU Depth-RNN + Fixed Muon** as our new standard architecture going into Phase 5.

### 2.4 3-Point Muon Bracket & Exact Weight-RMS Equilibrium Law on `32m-looped16-gru`

Before launching `1.5B`-token Phase 5.2 runs on our winning `coregrad-32m-looped16-gru` (`33.04M`), we ran a fast 2-point `100M`-token (`762`-step) Muon LR/WD bracket against Run D (`seed=1337`; Steps `300` and `600` are 100% on the flat WSD plateau in all three runs):

| Config (`muon_lr` / `wd`) | Step 300 BPB | **Step 600 BPB** | **Step 762 (`100M`) BPB** | `wRMS` (@600 / @762) | `actRMS` (@600 / @762) | `loop_cos` (@600) | `rep4(T.7)` (@300 / @600) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`gentle` (`0.015` / `0.03`)** | **`1.4858`** | **`1.1644`** | **`1.0854`** | `0.086` / **`0.090`** | `10.1` / **`12.3`** | `0.961` | **`1.6%`** / **`21.4%`** |
| Baseline (`0.020` / `0.10`, Run D) | `1.5246` | `1.1903` | *(plateau)* | `0.079` / `0.085` *(eq)* | `8.6` / `10.4` | **`0.951`** | `10.4%` / `23.2%` |
| `hot` (`0.035` / `0.05`) | `1.4924` | `1.1795` | `1.0913` | `0.159` / `0.159` *(eq)* | `40.7` / `44.8` | `0.965` | `7.0%` / `44.6%` |

**Empirical Ornstein-Uhlenbeck Equilibrium Law:** Across all three points, Muon's steady-state 2D weight RMS matches $\mathrm{wRMS}_{\mathrm{eq}} \approx 0.190 \sqrt{\eta_{\mathrm{muon}} / \lambda_{\mathrm{wd}}}$ to 3 digits (`0.020/0.10`: predicted `0.085`, measured `0.0846`; `0.035/0.05`: predicted `0.159`, measured `0.1588`; `0.015/0.03` at step 600: predicted `0.0866`, measured `0.0858`). We lock **`muon_lr = 0.015, weight_decay = 0.05`** (`wRMS_eq ≈ 0.104`, keeping `gentle`'s winning step size while guaranteeing bounded weight/activation norms over `11,400+` steps) for Phase 5.2.

---

## 3. Phase 5.1 — `coregrad-DSL`, Compact `LoT`, and the BPE Operator-Spacing Discovery

To overcome the $p^D$ BPE subword-drift cliff seen in English `<|think|>` chains (§2.2B), we built a unified, sandboxed ASCII-functional DSL ([`dsl.py`](../src/pyrenoia/tools/dsl.py), `34/34` tests in [`test_dsl.py`](../tests/test_dsl.py)) wired transparently behind `calc(expr)` — supporting arithmetic, `let`, short-circuit `if`, `1..n` ranges, `|>` pipelines, bounded recursion, SymPy (`solve/diff/int/simplify/expand/factor/subs/limit`), and an exact forward-chaining Horn/exclusion prover (`prove(...)`).

We then ran a controlled 5-step ablation on our locked unseen-vocabulary logic benchmark (`D = 2..12`, [`run_logic_depth_probe.py`](../scripts/run_logic_depth_probe.py), trained only on `D ∈ {2,3,4,5}`):

| Model | Mode / Representation | Mean ID (`d2,4,5`) | **Mean OOD (`d6–12`)** | `d2` | `d5` | `d6` | `d8` | `d10` | `d12` | Tool Valid (`d2–5`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `25m-looped14` | `cot` (English prose) | `38.3%` | `37.5%` | `55.0%` | `27.5%` | `37.5%` | `45.0%` | `32.5%` | `35.0%` | — |
| `25m-looped14` | `lot` (upfront `bind:`, 32w) | `40.0%` | `40.0%` | `37.5%` | `42.5%` | `40.0%` | `37.5%` | `50.0%` | `32.5%` | — |
| `25m-looped14` | `dsl` tight (`a->b`, 32w) | `36.7%` | `23.1%` | `45.0%` | `30.0%` | `22.5%` | `22.5%` | `22.5%` | `25.0%` | `95.8%` |
| `25m-looped14` | `dsl` tight (`a->b`, open-vocab) | `44.2%` | `23.1%` | `55.0%` | `35.0%` | `27.5%` | `30.0%` | `17.5%` | `17.5%` | `95.8%` |
| **`25m-looped14`** | **`dsl` BPE-aligned (`a -> b`, open-vocab)** | **`78.3%`** | **`44.4%`** | **`82.5%`** | **`75.0%`** | **`60.0%`** | **`52.5%`** | `37.5%` | `27.5%` | **`99.2%`** |
| `45m-looped14` | `cot` (English prose) | `42.5%` | `35.0%` | `55.0%` | `25.0%` | `50.0%` | `40.0%` | `25.0%` | `25.0%` | — |
| `45m-looped14` | `lot` (upfront `bind:`, 32w) | `30.0%` | `20.0%` | `35.0%` | `20.0%` | `37.5%` | `17.5%` | `12.5%` | `12.5%` | — |
| `45m-looped14` | `dsl` tight (`a->b`, 32w) | `32.5%` | `18.8%` | `45.0%` | `27.5%` | `22.5%` | `17.5%` | `17.5%` | `17.5%` | `90.0%` |
| `45m-looped14` | `dsl` tight (`a->b`, open-vocab) | `54.2%` | `30.0%` | `65.0%` | `52.5%` | `32.5%` | `32.5%` | `25.0%` | `30.0%` | **`100.0%`** |
| **`45m-looped14`** | **`dsl` BPE-aligned (`a -> b`, open-vocab)** | **`76.7%`** | **`50.0%`** | **`87.5%`** | **`67.5%`** | **`65.0%`** | `42.5%` | **`60.0%`** | `32.5%` | **`99.2%`** |

**Three Sharp Design Laws Discovered Before Phase 5.2:**
1. **No Lookahead Headers (`lot` falsification):** Emitting `bind: P0=...; P1=...` in *solution order* on Line 1 forces an autoregressive model to solve the entire shuffled graph in weights before its first reasoning step (`45m` collapsed to `20.0%` OOD). Left-to-right translation into `prove(...)` requires only `O(1)` lookahead.
2. **Never Use Small Fixed Vocabularies in Synthetic Generators:** Training on only 32 fixed fictional words caused `loss → 0.0001` memorization; the model hallucinated memorized training predicates (`tovix`) onto unseen eval words. Expanding to `3,400+` disjoint training pseudowords (`_OPEN_TRAIN_PREDS`) immediately lifted `45m` by `+21.7%` ID / `+11.2%` OOD.
3. **BPE Operator-Spacing Alignment (`+34%` ID / `+20%` OOD from whitespace alone!):** In byte-level BPE, prose words carry a leading space (`" treldon"` → `[1870, 468, 294]`), whereas tight operators strip it (`"treldon->plendor"` → `[115, 293, 468, 294, 538, 484, 479, 305]`, 8 tokens, **zero** leading-token match). Padding operators with single spaces (`" treldon -> plendor"` → `[1870, 468, 294, 4919, 566, 479, 305]`) uses **fewer tokens** while restoring **100% exact token-ID identity** for induction/copy heads — catapulting `25m-looped14` to **`78.3% ID / 44.4% OOD`** (`+40.0%` ID over English `cot`) and `45m-looped14` to **`76.7% ID / 50.0% OOD`** (`d2 = 87.5%`, `d10 = 60.0%`, `99.2%` valid syntax), even on pre-fix checkpoints still suffering repetition loops at `d10–d12`.

---

## 4. Phase 5.2 — Interleaved Pre/Post WSD Mid-Training A/B on `coregrad-32m-looped16-gru` (`1.5B` Tokens)

We trained **`coregrad-32m-looped16-gru`** (`33.04M` params, `2+4×3+2` Outer GRU Depth-RNN, locked `muon_lr=0.015, wd=0.05`) to a reusable **`1.2B`-token pure WSD plateau** (`decay_fraction=0.0`, `mean_bpb=0.9374` best / `0.9404` final, `wRMS=0.120`, `actRMS=13.1`, `loop_cos=0.839`, `rep4(T0/T.7)=48%/14%`, `94.8k tok/s`, `7.57 GB` VRAM), then branched two controlled **`300M`-token decays** inheriting the exact plateau Muon state (`1.5B` total pretraining/decay tokens):

- **Branch A (`Sequential` Baseline):** `300M` pure pretraining cosine decay (`p5a_decay`: **`mean_bpb = 0.8471`**, beating `45m-dense` `0.8609` at 25% fewer params, `actRMS=8.3`, `loop_cos=0.782`, `rep4(T.7)=10.1%`) → full 2-epoch masked SFT (`p5a_sft`, `3,910` steps / `256M` tok, `~50 min`) on `data/phase5/sft/train.jsonl` (`193,250` Phase 3 + BPE-aligned `coregrad-DSL` trajectories).
- **Branch B (`Interleaved` 50/50):** `300M` mixed cosine decay (`p5b_interleaved`, `~54 min`) blending 50% full-LM pretraining replay + 50% packed assistant-masked Phase 5 trajectories inside every `grad_accum` step (`rep4(T0/T.7) = 45%/6%`, `actRMS = 8.5`) — evaluated **with zero extra SFT (`p5b_interleaved`)** and after a light 600-step / `7.5`-min polish (**`p5b_polish`**).

### Locked 1.5B Head-to-Head Scoreboard (`33.04M` Outer-GRU vs. `125M` Dense Reference)

| Metric (Locked Benchmarks) | Branch A: `p5a_sft` (Sequential) | **Branch B: `p5b_interleaved` (0 extra SFT!)** | **Branch B+: `p5b_polish` (+7.5m polish)** | Ref: `125m` dense (`6.0B`, `sft_v2`) |
|---|---:|---:|---:|---:|
| **Post-Trained Val BPB *(Forgetting)*** | `1.0169` *(+0.170 loss!)* | **`0.8903` (`−0.1266` better!)** | **`0.8978`** | — |
| `cosmo` / `code` / `finemath` / `edu` BPB | `0.784 / 0.894 / 1.169 / 1.221` | **`0.698 / 0.690 / 1.036 / 1.137`** | `0.702 / 0.703 / 1.045 / 1.142` | — |
| **Phase 5 SFT Val Loss** | `0.8578` | `0.8553` | **`0.8424`** | — |
| **Gate 2 Tool Syntax** | `100.0%` (`371/371`) | **`100.0%` (`372/372`)** | **`100.0%` (`372/372`)** | `100.0%` |
| **Gate 2 Calc Accuracy** | `100.0%` (`100/100`) | **`100.0%` (`100/100`)** | **`100.0%` (`100/100`)** | `100.0%` |
| **Gate 2 Grounded Retrieval** | `98.9%` (`89/90`) | **`100.0%` (`90/90`)** | **`100.0%` (`90/90`)** | `94.4%` (`85/90`) |
| **Gate 2 Citation Rate (Halluc.)** | `98.9%` (`0`) | **`100.0%` (`0`)** | **`100.0%` (`0`)** | `96.7%` (`0`) |
| **Gate 2 Abstention** | `100.0%` (`30/30`) | **`100.0%` (`30/30`)** | **`100.0%` (`30/30`)** | `100.0%` |
| **OOD Chat No-Tool Routing** | `100.0%` (`4/4`) | **`100.0%` (`4/4`)** | **`100.0%` (`4/4`)** | `100.0%` |
| **OOD SQuAD v2 Target Cite / Span EM** | `56.0%` / **`32.0%`** | `56.0%` / `30.0%` | **`58.0%`** / `30.0%` | `80.0%` / `24.0%` |
| **OOD SQuAD v2 Unans. Abstain** | **`48.0%`** | `34.0%` | `38.0%` | `16.0%` |
| **OOD GSM8K EM / Syntax** | **`8.0%`** / `100%` | **`8.0%`** / `100%` | **`8.0%`** / `100%` | `4.0%` / `100%` |
| **Locked `coregrad-DSL` (160 tasks)** | `96.2%` (`154/160`) | **`97.5%` (`156/160`)** | **`97.5%` (`156/160`)** | — |
| — `bindings` / `pipelines` / `symbolic` | `100% / 100% / 100%` | **`100% / 100% / 100%`** | **`100% / 100% / 100%`** | — |
| — `logic` (`prove`, unseen `_EVAL_PREDS` `d2–8`) | `85.0%` (`34/40`) | **`90.0%` (`36/40`)** | **`90.0%` (`36/40`)** | — |
| **Grammar / 4-Way Completion** | `90.6%` / `45.8%` | `87.5%` / `45.8%` | `84.4%` / **`50.0%`** | `93.8%` / `62.5%` |

**Verdict — Decisive Win for Interleaved WSD (`Branch B` / `B+`):**
1. **Perfect Gate 2 (`100/100/100/100(0h)/100`) & `97.5%` `coregrad-DSL` at `33.04M` params:** With **zero separate SFT**, `p5b_interleaved` beat our `125M` dense reference (`6.0B` tok) on Gate 2 retrieval (`100.0%` vs `94.4%`), OOD SQuAD EM (`30.0%` vs `24.0%`), OOD SQuAD unanswerable abstention (`34–38%` vs `16%`), and OOD GSM8K (`8.0%` vs `4.0%`), while hitting `100%` on DSL bindings, pipelines/recursion, and SymPy algebra/calculus and **`90.0%`** on unseen-vocab multi-step `prove()` (`d2–d8`).
2. **Catastrophic Forgetting Nearly Eliminated:** Sequential 2-epoch SFT degraded validation BPB by `+0.170` (`0.8471 → 1.0169`, hurting `code-starcoder` by `+0.247` BPB), whereas 50/50 interleaved WSD decay retained **`0.8903` BPB** (`−0.1266` BPB better general language/code retention) while *also* beating sequential SFT on Gate 2, `coregrad-DSL`, and SFT val loss (`0.8553` vs `0.8578`; `0.8424` after 7.5-min polish).

### 4.1 Scaling the Winning Interleaved Recipe to `3.5B` Tokens (`3.0B` Plateau + `500M` Interleaved Decay)

Using WSD's zero-waste resumability, we resumed `coregrad_32m_gru_p5base` directly from `1.2B → 3.0B` tokens (`step 9,155..22,888`, plateau `mean_bpb: 0.9404 → 0.9119`, plateau `grammar: 84.4% → 96.9%`, `rep4(T.7): 13.9% → 6.4%`), then branched a **`500M`-token 50/50 interleaved decay** (`coregrad_32m_gru_3.5b_interleaved`, `3.5B` total) + light 600-step polish (`coregrad_32m_gru_3.5b_polish`):

| Metric (`coregrad-32m-looped16-gru`, `33.04M`) | `1.5B` `p5b_interleaved` | `1.5B` `p5b_polish` | **`3.5B` `3.5b_interleaved`** | **`3.5B` `3.5b_polish`** |
|---|---:|---:|---:|---:|
| **Post-Trained Val BPB** | `0.8903` | `0.8978` | **`0.8622`** (`−0.0281`) | **`0.8706`** (`−0.0272`) |
| `cosmo` / `code` / `finemath` / `edu` BPB | `0.698 / 0.690 / 1.036 / 1.137` | `0.702 / 0.703 / 1.045 / 1.142` | **`0.671 / 0.664 / 1.004 / 1.111`** | `0.677 / 0.677 / 1.012 / 1.117` |
| **Phase 5 SFT Val Loss** | `0.8553` | `0.8424` | `0.8311` | **`0.8232`** (`−0.0192`) |
| **Grammar / Greedy `T=0` `rep4`** | `87.5%` / `45.0%` | `84.4%` / — | **`90.6%` / `40.3%`** | **`90.6%`** / — |
| **Residual `actRMS` / `loop_cos`** | `8.5` / `0.804` | — | **`5.6` / `0.791`** | — |
| **Gate 2 (Syntax / Calc / Retr / Cite / Abst)** | **`100 / 100 / 100 / 100(0h) / 100`** | **`100 / 100 / 100 / 100(0h) / 100`** | `100 / 100 / 98.9 / 98.9(0h) / 100` | **`100 / 100 / 100 / 100(0h) / 100`** |
| **Locked `coregrad-DSL` (160 tasks)** | `97.5%` (`156/160`) | `97.5%` (`156/160`) | **`98.8%` (`158/160`)** | **`98.8%` (`158/160`)** |
| — `logic` (`prove`, unseen `_EVAL_PREDS`) | `90.0%` (`36/40`) | `90.0%` (`36/40`) | **`95.0%` (`38/40`)** | **`95.0%` (`38/40`)** |
| — `bindings` / `pipelines` / `symbolic` | `100% / 100% / 100%` | `100% / 100% / 100%` | **`100% / 100% / 100%`** | **`100% / 100% / 100%`** |
| **OOD SQuAD Cite / Span EM / Unans. Abst.** | `56%` / `30%` / `34%` | **`58%`** / **`30%`** / `38%` | `32%` / `14%` / **`46%`** | `54%` / `24%` / `40%` |
| **OOD GSM8K EM / Tool Syntax** | `8.0%` / `100%` | `8.0%` / `100%` | **`10.0%` (`5/50`)** / `100%` | `8.0%` / `100%` |

**Takeaways from `1.5B → 3.5B`:**
- **Clear gains in fluency, symbolic reasoning, and math:** Post-trained BPB improved `−0.028` (`0.890 → 0.862`), SFT val loss improved `−0.019` (`0.842 → 0.823`), grammar hit **`90.6%`** (`96.9%` on the 3.0B plateau), `actRMS` stayed rock-solid at **`5.6`**, greedy `T=0` repetition fell to **`40.3%`** (our lowest ever), GSM8K reached **`10.0%`** (`2.5×` `125m`), and locked `coregrad-DSL` hit **`98.8%` (`158/160`, `95.0%` unseen-vocab `prove()`!)**.
- **Light 600-step polish (`7.5 min`) is valuable after a long 500M interleaved decay:** Without polish, `3.5b_interleaved` became slightly over-cautious on OOD SQuAD v2 (`46%` unans. abstention, `32%/14%` cite/EM); 600 polish steps immediately restored SQuAD cite/EM (`54%/24%`), hit a perfect **`100/100/100/100(0h)/100`** on Gate 2, and preserved **`98.8%`** `coregrad-DSL` and **`0.8706`** BPB.
- **Core Thesis Validated:** A **`33.04M`** (`24.65M` non-embedding) `2+4×3+2` Outer GRU core reliably hits **100% Gate 2** and **98.8% `coregrad-DSL`**, confirming this compact trunk is ready to serve as the language-agnostic engine for **Phase 5.3** (including **Option C: Multi-Script "World Core"**).

---

## 5. Gate 4 (Phase 5.3A) — `coregrad-Byte` (H-Net UTF-8 Dynamic Patching) vs. `16k` BPE

To eliminate BPE vocabulary lock-in forever without losing effective sequence length, we implemented **`coregrad-32m-hnet-gru`** ([`hnet.py`](../src/pyrenoia/model/hnet.py), [`byte_tok.py`](../src/pyrenoia/tokenizer/byte_tok.py)): raw **UTF-8 bytes (`0..255`) + `32` protocol tokens = `288` vocab** (`0.15M` emb params → **`25.59M` total / `25.44M` non-emb = `99.4%` active compute**), `2` compiled `flex_attention` sliding-window (`W=256`) byte encoder layers → zero-mean `LayerNorm` cosine-similarity H-Net router (`target_ratio=4.5`) → `4×3` Outer-GRU global core → parallel $O(\log M)$ causal EMA smoothing + STE confidence-gated upsampler → `2` local byte decoder layers (`38/38` unit tests verifying bit-for-bit causality and exact router gradient flow).

We trained **`gate4_32m_hnet_gru_1.2gb`** on **`1.20 GB` of raw UTF-8 text** (`2,288` steps × `524,288 B/step`, `seq_len=4096`, `mb=4, ga=32`, `muon_lr=0.015, wd=0.05`, `146.2 min`, `134.3k B/s`, `8.56 GB` VRAM) — matching our `300M`-token (`1.19 GB` UTF-8) `16k`-BPE `diag300m_32m_looped16_gru` (`33.04M` params) 1:1 on raw text volume.

### Direct Same-Raw-Text BPB Audit (`319 KB` of Identical Held-Out Validation Text per Model)

*(We also caught and fixed a truncation bug in `prepare_byte_shards.py`'s `manifest.json` that inflated `bpt` on capped val files; the table below reports exact, audited NLL / (UTF-8 bytes × ln 2) evaluated directly on the exact same decoded held-out validation strings for both models.)*

| Metric (Matched `~1.20 GB` UTF-8 Text) | `16k-BPE` `32m-looped16-gru` (`33.04M` total) | **`coregrad-Byte` `32m-hnet-gru` (`25.59M` total, −23% params!)** | Delta (`H-Net − BPE`) |
|---|---:|---:|---:|
| **Direct Same-Text Mean BPB** | **`1.0358`** | **`1.0539`** | **`+0.0181` (PASS `≤ 0.03`!)** |
| — `code-starcoder` (`85.7 KB`) | `0.8328` | **`0.8011`** | **`−0.0318` (H-Net wins!)** |
| — `finemath` (`70.1 KB`) | `1.1470` | `1.1625` | `+0.0155` |
| — `cosmo` (`82.7 KB`) | `0.8724` | `0.9140` | `+0.0416` |
| — `edu-en` (`80.7 KB`) | `1.2910` | `1.3380` | `+0.0470` |
| **4-Way Completion Probe** | `37.5%` | **`50.0%` (`+12.5%`!)** | **`+12.5%`** |
| **Grammar Minimal Pairs** | `87.5%` | `81.2%` | `−6.3%` |
| **Sampled `T=0.7` / Greedy `T=0` `rep4`** | `18.0%` / `76.0%` | **`8.0%` / `37.0%` (½ of BPE!)** | **−10% / −39%** |
| **Health Vitals (`wRMS` / `actRMS` / `loop_cos` / `gate`)** | `0.078` / `6.6` / `0.886` / `0.73` | **`0.105` / `4.3` / `0.831` / `0.82`** | Rock-solid |
| **Learned Compression Ratio `R` (Train / Val)** | `3.96` B/tok *(fixed BPE)* | **`3.56` / `4.36` B/chunk *(learned)*** | Self-learned |
| **Invalid UTF-8 bytes in samples (Step 300+)** | — | **`0` (100% valid UTF-8)** | Zero `\ufffd` |

**Self-Learned UTF-8 Chunks at Step 2,288 (Zero Tokenizer, Zero Dictionary):**
```text
The| quick| br|own| fo|x| ju|mps| ove|r| the| la|zy| do|g|.
def| fi|b|(n|)|: return| n| if| n| |<=| 1| e|lse| fi|b|(n| |-| 1|) |+| fi|b|(n| |-| 2|)
pr|ove|(|[| x| |: tr|el|don|, trel|don| |->| pl|end|or| |]|, x| |: plend|or|)
```

**Gate 4 Step 1 Verdict — PASS:** With **23% fewer parameters (`25.59M` vs `33.04M`)** and **zero BPE tokenizer**, `coregrad-Byte` landed within **`+0.0181 BPB`** of `16k` BPE on English, **beat `16k` BPE outright on code (`−0.0318 BPB`)**, beat `16k` BPE on 4-way completions (`50.0%` vs `37.5%`), halved repetition (`8%` / `37%` vs `18%` / `76%`), generated 100% valid UTF-8 from step 300 onward, and self-discovered crisp word, Python keyword, and DSL operator (`|<=|`, `|->|`) boundaries purely from gradients.

### 5.1 Gate 4 Step 2 — Byte-Level Phase 5 SFT, Gate 2 & `coregrad-DSL` Verification

Fine-tuned `runs/gate4_32m_hnet_gru_1.2gb/best.pt` (`25.59M`, pretrained on only `1.20 GB` ≈ `300M` BPE-tok eq — `5×` less pretraining than our `1.5B` BPE runs!) with `2,400` masked SFT steps (`314.6M` bytes, `seq_len=4096`, `39.0 min`, `best_val_loss=0.3223`, `8.14 GB` VRAM):

| Benchmark | `coregrad-Byte` `25.59M` (`300M` BPE-eq base, `4KB` ctx) | Ref: `25m-looped14` `16k`-BPE (`1.5B` base, `8KB` ctx) | Notes |
|---|---:|---:|---|
| **Gate 2 Tool Syntax** | **`100.0%` (`373/373`)** | `100.0%` | Zero byte syntax errors! |
| **Gate 2 Calc Accuracy** | **`100.0%` (`100/100`)** | `98.0%` | Perfect exact byte arithmetic |
| **Gate 2 Grounded Retrieval** | **`91.1%` (`82/90`)** | `86.7%` | Beats `25m-looped14` with `5×` less pretraining! |
| **Gate 2 Citation Rate (Halluc.)** | **`96.7%` (`0` halluc.)** | `94.4%` (`0` halluc.) | Zero hallucinated doc IDs |
| **Gate 2 Abstention** | **`100.0%` (`30/30`)** | `100.0%` | Perfect abstention |
| **Locked `coregrad-DSL` (160 tasks)** | **`90.0%` (`144/160`, `100%` valid `153/153`)** | — | **`100%` `bindings`, `100%` `pipelines`, `100%` `symbolic`**, `60%` `logic` |
| **OOD GSM8K EM / Syntax** | **`4.0%`** / **`100.0%` (`159/159`)** | `10.0%` / `100%` | Matches `125m` (`4%`) with `5×` less pretraining |
| **OOD Chat Routing** | `75.0%` (`3/4`) | `100.0%` | — |
| **OOD SQuAD v2 Cite / EM** | `0.0%` / `6.0%` *(4KB ctx clip!)* | `60.0%` / `14.0%` | `k=3` SQuAD passages (`~4.5–5.5 KB`) exceeded `4096 B` window → confirms need for **`8,192 B` context** in `PyrenoiaByteLM v2`! |

**Gate 4 Verdict — PASSED (with clear v2 upgrade path):** A `25.59M` raw UTF-8 H-Net model with only `300M` BPE-eq pretraining achieved **`100%` tool syntax**, **`100%` calc**, **`91.1%` retrieval (`0` hallucinated)**, **`100%` abstention**, and **`100%` on DSL bindings, functional `|>` pipelines, and SymPy algebra/calculus** byte-by-byte. The SQuAD v2 `4 KB` clipping cleanly identifies why verifying `8,192 B` context and byte/core capacity allocation is the right prerequisite before multi-script scaling.

### 5.2 `PyrenoiaByteLM` Architecture, Capacity Distribution & Hyperparameter A/B (`7` Controlled `300 MB` Arms)

Before scaling into multi-script pretraining (Phase 5.3B), we ran a controlled **7-arm `300 MB` UTF-8 factorial** (`572` steps × `524,288 B/step`, `seed=1337`, exact `bpt=0.9998` shards, train-only `--compile-blocks`) testing (1) byte/core width allocation (`512/512` vs `384/768` vs `512/768`), (2) causal depthwise `Conv1d(k=4)` in local byte blocks, (3) Muon/AdamW learning rates, and (4) `4,096 B` vs `8,192 B` training and zero-shot context extrapolation:

| # | Arm | `d_byte / d_core` | `conv` | `ratio_w` | `LR (muon/adam)` | Params (ne) | `105 MB` BPB | `210 MB` BPB | **`300 MB` BPB (`L=4096`)** | **`L=8192` Zero-Shot** | `code` (`4k/8k`) | Grammar / 4-Way | `R` (val) | Time / VRAM |
| :-: | --- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **1** | **`v1_uniform`** | **`512 / 512`** | `0` | `0.03` | `0.015 / 8e-4` | `25.59M` (`25.44M`) | `1.9951` | `1.4620` | **`1.3112`** | **`1.3110`** | `1.166 / 1.155` | **`78.1%`** / `20.8%` | `4.02` | `29.1m` / `6.52 GB` |
| **2** | `v2_asym` | `384 / 768` | `4`* | `0.05` | `0.015 / 8e-4` | `35.18M` (`35.07M`) | **`1.6293`** | **`1.4397`** | `1.3281` | `1.3233` | `1.168 / 1.153` | `71.9%` / `29.2%` | `3.64` | `30.1m` / `6.64 GB` |
| **3** | `v2_hot` | `384 / 768` | `4`* | `0.05` | `0.020 / 1.2e-3` | `35.18M` (`35.07M`) | `1.6252` | `1.4546` | `1.3337` | `1.3286` | `1.176 / 1.161` | `65.6%` / **`37.5%`** | `4.06` | `29.6m` / `6.65 GB` |
| **4** | `v2_8kctx` | `384 / 768` | `4`* | `0.05` | `0.015 / 8e-4` (`L=8192`) | `35.18M` (`35.07M`) | `1.6531` | `1.4741` | `1.3494` | `1.3410` | `1.200 / 1.184` | `75.0%` / **`37.5%`** | `3.89` | `29.9m` / `6.97 GB` |
| **5** | `v2b_asym_noconv` | `384 / 768` | `0` | `0.03` | `0.015 / 8e-4` | `35.17M` (`35.06M`) | `2.0553` | `1.4916` | `1.3447` | `1.3431` | `1.198 / 1.187` | `75.0%` / `29.2%` | `4.18` | `31.8m` / `6.97 GB` |
| **6** | `v2c_widecore` | `512 / 768` | `0` | `0.03` | `0.015 / 8e-4` | `41.06M` (`40.91M`) | `1.8223` | `1.4626` | `1.3253` | `1.3206` | `1.167 / 1.152` | `71.9%` / `33.3%` | `5.07` | `34.3m` / `7.78 GB` |
| **7** | **`v1_conv`** | **`512 / 512`** | **`4`** | `0.03` | `0.015 / 8e-4` | `25.60M` (`25.45M`) | `1.7451` | `1.4528` | `1.3215` | `1.3174` | **`1.143 / 1.132`** | `75.0%` / `29.2%` | **`4.53`** | **`27.1m` / `5.61 GB`** |

*\*Arms 2–4 predated the residual-scaled `Conv1d` init fix (`wRMS=0.291` Kaiming default); Arm 7 uses residual-scaled init (`wRMS=0.085`, `loop_gate=0.56`).*

**Five Design Laws Locked Before Phase 5.3B Multilingual Scaling:**
1. **Train-Only `--compile-blocks` + `chunk_bucket=64` (`+40–51%` Speedup, `−2 to −3 GB` VRAM):** Compiling `enc_blocks`/`core_blocks`/`dec_blocks` strictly during `train()` and swapping back to raw eager blocks during `run_eval()` prevents variable eval/generation lengths from exhausting Dynamo's `recompile_limit`, boosting throughput from `134k B/s` (`8.56 GB`) to **`189–203k B/s` (`5.61–6.52 GB`)**.
2. **Do Not Starve `d_byte` — Prefer Uniform Width (`d_byte == d_core`):** Shrinking `d_byte` from `512 → 384` (Arm 5 vs Arm 6) hurt BPB by **`+0.0194`** (`+0.0225` at `8k`) by pinching byte reconstruction and the 288-way LM head. Uniform `512/512` (`nn.Identity()` bridge, zero `core_in/out_proj` bottleneck) beat both `384/768` (`−0.0335 BPB`) and `512/768` (`−0.0141 BPB`) at `300 MB` while using less VRAM and running faster.
3. **Hyperparameters Locked (`muon_lr=0.015, peak_lr=8.0e-4, wd=0.05, ratio_w=0.03`):** Hotter LRs (Arm 3: `0.020 / 1.2e-3`) degraded BPB (`+0.0056`), grammar (`−6.3%`), and raised `actRMS` (`3.3` vs `1.9`) and `dec_blocks wRMS` (`0.115` vs `0.086`).
4. **Zero-Shot `4,096 B → 8,192 B` Extrapolation Is Free (and Strictly Improves BPB):** Every `L=4096`-trained H-Net checkpoint improved when evaluated zero-shot at `L=8192` (`−0.0002` to `−0.0051 BPB`), because local `W=256` windows never exceed offset 256 and global chunk length stays at `M ≈ 1,950` inside RoPE's native range. Pretraining directly at `L=8192, mb=2` (Arm 4) hurt BPB by `+0.021` due to halved microbatch document diversity. **Optimal recipe:** pretrain at `L=4096, mb=4`, then anneal/SFT at `L=8192`.
5. **Residual-Init Causal `Conv1d(k=4)` (`Arm 7` vs `Arm 1`):** Costs only `+8k` params and cleanly locks the router onto exact `R = 4.53` compression (`12%` fewer core chunks than `v1_uniform`'s `R = 4.02`), delivering **`+7.4%` higher throughput (`203k B/s`, `27.1 min`)**, **`−0.91 GB` VRAM (`5.61 GB`)**, **`−0.0226 BPB` better code (`1.1319` at `8k`)**, and **`+8.4%` 4-way completion (`29.2%`)** at `+0.0064 BPB` (`8k`) on English prose — while natively fusing 2–4 byte UTF-8 multi-byte characters for non-Latin scripts in Phase 5.3B.

### 5.3 Phase 5.3B Stage 0 — Empirical Multilingual Capacity Scaling Law (`3 × 3` Grid)

To determine how much active capacity `coregrad-Byte` needs to support multiple languages and completely disjoint writing scripts without English regression, we streamed clean, deduplicated (`language_score >= 0.90`) `HuggingFaceFW/fineweb-2` slices (`deu_Latn`, `rus_Cyrl`, `arb_Arab`, `cmn_Hani` — `250 MB` train / `10 MB` official `test` val each, [`prepare_multilingual_byte_shards.py`](../scripts/prepare_multilingual_byte_shards.py)) alongside our cleaned English FineWeb-Edu byte shard, and ran a controlled **`3 × 3` capacity × script grid** using our locked uniform `PyrenoiaByteLM` (`Conv1d(k=4)`, `chunk_bucket=64`, train-only `--compile-blocks`, `muon_lr=0.015, wd=0.05`, `seed=1337`):

- **Model Sizes (`99.2–99.6%` non-embedding active compute):** `14.14M` (`d=384`, `4.06 GB` VRAM), `25.60M` (`d=512`, `5.61 GB`), and `54.72M` (`d=768`, `mb=2, ga=64`, `5.28 GB` VRAM, `117k B/s`).
- **Matched Per-Language Exposure (`150 MB` UTF-8 per trained language):** `K=1` (`en`, `150 MB`), `K=2` (`en+de` same Latin script, `300 MB`), `K=4` (`en+ru+ar+zh` 4 disjoint scripts, `600 MB`). All 5 languages are evaluated at every checkpoint (italic = untrained zero-shot BPB).

| Size (`N`) | Mix (`K`) | Trained Mean BPB | `en` BPB | `de` BPB | `ru` BPB | `ar` BPB | `zh` BPB | `R` (val) | `wRMS` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `14.14M` | `k1_en` (`K=1`, `150 MB`) | **1.7622** | **1.7622** | *3.9302* | *3.7338* | *5.8001* | *6.9736* | `4.76` | `0.069` |
| `14.14M` | `k2_ende` (`K=2`, `300 MB`) | **1.6390** | **1.6281** | **1.6498** | *2.8302* | *3.0547* | *5.7594* | `3.64` | `0.104` |
| `14.14M` | `k4_4script` (`K=4`, `600 MB`) | **1.5383** | **1.6245** | *3.5608* | **1.0790** | **1.2439** | **2.2058** | `2.98` | `0.119` |
| `25.60M` | `k1_en` (`K=1`, `150 MB`) | **1.6770** | **1.6770** | *3.6602* | *3.3455* | *4.6715* | *6.0390* | `4.38` | `0.059` |
| `25.60M` | `k2_ende` (`K=2`, `300 MB`) | **1.5620** | **1.5453** | **1.5787** | *2.9030* | *2.9690* | *5.3508* | `4.16` | `0.083` |
| `25.60M` | `k4_4script` (`K=4`, `600 MB`) | **1.5058** | **1.5989** | *3.4820* | **1.0475** | **1.2073** | **2.1695** | `4.47` | `0.098` |
| `54.72M` | `k1_en` (`K=1`, `150 MB`) | **1.6236** | **1.6236** | *3.5994* | *3.0247* | *3.2676* | *6.7523* | `4.16` | `0.049` |
| `54.72M` | `k2_ende` (`K=2`, `300 MB`) | **1.5266** | **1.5121** | **1.5412** | *2.9498* | *3.0896* | *6.1212* | `4.27` | `0.071` |
| **`54.72M`** | **`k4_4script` (`K=4`, `600 MB`)** | **`1.4368`** | **`1.5151`** | *`3.3521`* | **`0.9979`** | **`1.1387`** | **`2.0954`** | **`4.36`** | **`0.082`** |

**Four Empirical Scaling Laws Discovered:**
1. **Same-Script Addition (`EN → EN+DE`) Has Zero Penalty and Strong Positive Transfer ($\gamma_{\text{same}} \approx 0.0\text{–}0.15$):** At matched `150 MB` English exposure, adding German *improved* English BPB by `−0.11` to `−0.13 BPB` at every model size (`14M: 1.762→1.628`, `26M: 1.677→1.545`, `55M: 1.624→1.512`), and even at matched `75 MB` English (`K=1@75M` vs `K=2@150M`), `75 MB` of German improved English by **`−0.19` to `−0.24 BPB`**.
2. **Cross-Script Phase Transition Between `25.6M` and `54.7M` ($\gamma_{\text{script}} \approx 0.35$):** Moving from 1 script (`K=2` `EN+DE`) to 4 completely disjoint scripts (`K=4` `EN+RU+AR+ZH`, at matched `150 MB` EN and healthy `R ≈ 4.3–4.5`) pinched `25.60M` (`EN` regressed **`+0.0536 BPB`**, `1.5453 → 1.5989`, while `14.14M` had to collapse `R → 2.98` to cope). Scaling `25.60M → 54.72M` produced **accelerating returns** on `K=4` (`−0.0690 BPB` mean, **`−0.0838 BPB` on EN**, nearly 2× the `K=2` gain of `−0.0354`), **completely erasing cross-script interference** (`54.72M` `K=4` `en = 1.5151` vs `K=2` `en = 1.5121`, `Δ = +0.0030 BPB`!) and hitting **sub-1.0 BPB on Cyrillic (`0.9979`)**, `1.1387` on Arabic, and `2.0954` on Chinese. Log-linear interpolation gives $N^*(4\text{ scripts}) \approx 41.6\text{M}$ to match `25.6M` single-script EN quality → **empirical script-class exponent $\gamma_{\text{script}} \approx 0.35$** (matching our Chapter 10 prediction!).
3. **Zero-Tokenizer 4-Script Generation Validity:** Prompting `stage0_55m_k4_4script` across English, Russian (2B Cyrillic), Arabic (2B RTL), and Chinese (3B CJK) produced **100% valid internal UTF-8 multi-byte sequences** with coherent, script-native prose from only `150 MB`/language (`~37M` BPE-equiv tokens/lang).
4. **Right-Sized Stage 1 Flagship Prediction:** Because same-script languages cost $\gamma_{\text{same}} \approx 0.1$ and distinct scripts cost $\gamma_{\text{script}} \approx 0.35$, our **`54.72M` (`d=768`, `5.28 GB` VRAM, `117k B/s`)** uniform `PyrenoiaByteLM` already has headroom for **5–6 distinct scripts (`~8–10` languages)** — and scaling one step further to **`~75M` (`d=896`)** leaves comfortable margin for 6+ scripts + `coregrad-DSL` + on-demand continual language expansion while still fitting comfortably on one 12 GB RTX 4070 Ti!

### 5.4 Phase 5.3B Stage 1A — `coregrad-75m-byte` (`9` Languages / `6` Scripts + Reasoning Anchor, `4.0 GB` WSD Plateau)

Trained our empirically right-sized **`coregrad-75m-hnet-v2-conv`** ([`model_75m_hnet_v2_conv.yaml`](../configs/model_75m_hnet_v2_conv.yaml), **`74.73M` total / `74.47M` active non-emb = `99.7%` compute**, uniform `d=896`, `14Q/7KV`, `2+4×3+2` Outer GRU, residual-init `Conv1d(k=4)`, `chunk_bucket=64`) on a 100% public, reproducible `5.01 GB` 12-domain UTF-8 corpus (`en` `14%`, `de` `7%`, `fr` `7%`, `la` Lorem-filtered `6%`, `grc` Classical/Polytonic Greek `6%`, `ar` `6%`, `sa` Sanskrit Devanagari `6%`, `bo` Tibetan `7%`, `zh` Chinese `6%`, plus `code` `15%`, `finemath` `10%`, `cosmo` `10%`) for **`4.00 GB` (`7,629` steps, flat WSD plateau `decay_fraction=0.0`, `804.7 min`, `82.2k B/s`, `6.55 GB` VRAM)**:

- **Overall Plateau Vitals (Zero LR Decay Yet!):** `mean_bpb = 1.1414` (`L=4096`) → **`1.1272` zero-shot at `L=8,192`** (`−0.0142 BPB`, **12/12 domains improved**!); English grammar `90.6%` (`step 7500`) / `81.2%` (`step 7629`); 4-way `45.8%`; `actRMS = 4.2`, `rep4(T0/T.7) = 44%/8%`, `loop_cos = 0.763`, `gate = 0.91`, Transformer `max wRMS = 0.063–0.072`.
- **100% Valid UTF-8 Across All 9 Languages / 6 Scripts + Code:** Live `T=0.7` sampling produced `10/10` valid internal UTF-8 streams — including genuine polytonic Ancient Greek breathings/accents, grammatical Sanskrit Devanagari with conjunct ligatures, and coherent Classical Dharma Tibetan prose.

| Domain | Script / Role | `L=4096` BPB | **`L=8192` 0-Shot BPB** | `Δ(8k−4k)` | Learned `R` (B/chk) | `Bits/Chunk` | `MidUTF8%` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`bo`** | Tibetan (3B/ch) | `0.5527` | **`0.5429`** | `−0.0098` | `5.23` | `2.89` | `90.7%` |
| **`code`** | Reasoning Anchor | `0.6603` | **`0.6123`** | **`−0.0480`** | `3.29` | `2.17` | `0.0%` |
| **`sa`** | Sanskrit Devanagari (3B/ch) | `0.7489` | **`0.7361`** | `−0.0128` | `4.16` | `3.11` | `83.6%` |
| **`cosmo`** | Reasoning Anchor | `0.8945` | **`0.8864`** | `−0.0081` | `4.04` | `3.61` | `0.2%` |
| **`grc`** | Classical Greek (2B/ch) | `0.9297` | **`0.9200`** | `−0.0097` | `3.68` | `3.42` | `41.3%` |
| **`finemath`** | Reasoning Anchor | `1.0643` | **`1.0416`** | `−0.0227` | `3.09` | `3.29` | `6.4%` |
| **`ar`** | Arabic (2B/ch) | `1.1440` | **`1.1343`** | `−0.0098` | `3.24` | `3.71` | `28.5%` |
| **`fr`** | French (Latin) | `1.2370` | **`1.2234`** | `−0.0136` | `3.65` | `4.52` | `6.1%` |
| **`en`** | English (Latin) | `1.2880` | **`1.2785`** | `−0.0095` | `3.52` | `4.54` | `0.2%` |
| **`de`** | German (Latin) | `1.4804` | **`1.4705`** | `−0.0099` | `3.49` | `5.16` | `2.9%` |
| **`la`** | Classical Latin | `1.5802` | **`1.5732`** | `−0.0070` | `3.20` | `5.05` | `0.0%` |
| **`zh`** | Chinese Han (3B/ch) | `2.1166` | **`2.1072`** | `−0.0094` | `2.82` | `5.98` | `74.7%` |

**Key Information-Theoretic & Router Discoveries:**
1. **UTF-8 Expansion Explains Cross-Script BPB Spread:** Raw BPB reflects bytes-per-character (`2.76–2.90` for `sa`/`bo` → `1.63–2.10 bits/char`, matching Latin's `1.63 bits/char`; `2.70` for `zh` → `5.79 bits/Hanzi` ≈ `~7 bits/word`, matching English's `~7.2 bits/word`). On normalized compression (`BPB / H0`), `zh` (`0.356`) actually slightly outperforms `la` (`0.362`).
2. **H-Net Self-Adapted `R` Across Scripts & Discovered Causal End-of-Character Placement:** Purely from gradients, the router stretched low-entropy Tibetan (`5.23 B/chunk`) and Sanskrit (`4.16`) while shrinking high-entropy Chinese to `2.82 B/chunk` (~1 Hanzi/chunk) — and placed `75–91%` of multi-byte boundaries on final UTF-8 continuation bytes so the completed character vector `h[b_last]` enters the global `4×3` Outer-GRU core! Still, `Bits/Chunk` spans `2.17–5.98` (`2.75×` spread), leaving clear headroom for **entropy-adaptive (constant-bits/chunk)** or **2-stage hierarchical H-Net** A/B tests.

### 5.5 Multi-Script H-Net Routing A/B (`500 MB` × 3 Arms on All 12 Domains)

To test whether purely self-learned routing upgrades outperform 1-stage fixed-byte `target_ratio = 4.5` across our 6-script / 9-language + reasoning corpus (`data/multilingual_stage1/`), we ran a controlled **3-arm `500 MB` (`953` steps, `seed=1337`) A/B** at `~26M` scale (`mb=4, ga=32, L=4096`, `4%` warmup, `20%` cosine decay, `--compile-blocks`):
- **Arm 1 (`ms_ab_baseline_1stage`, `25.60M`):** 1-stage fixed `target_ratio = 4.5` bytes/chunk.
- **Arm 2 (`ms_ab_entropy_1stage`, `25.60M`, 0 extra params):** 1-stage **Entropy-Adaptive Constant-Bits/Chunk** (`target_N(seq) = clamp(4.8 / seq_bpb, 2.5, 10.0)` computed per sequence from detached next-byte CE).
- **Arm 3 (`ms_ab_2stage_hier`, `26.38M`, iso-8-block):** **2-Stage Hierarchical H-Net** (`1` byte enc → `R0=2.5` → `1` mid enc → `R1=2.5` → `4×3` Outer-GRU core → `1` mid dec → `1` byte dec, zero parsing rules).

| Metric (`500 MB` on 12 Domains) | **Arm 1: Baseline 1-Stage** (`25.60M`) | **Arm 2: Entropy-Adaptive** (`25.60M`) | **Arm 3: 2-Stage Hier.** (`26.38M`) |
| --- | :---: | :---: | :---: |
| **Wall-Clock / Peak VRAM** | `45.6 min` / `6.62 GB` | `54.7 min` (`+20%`) / `6.71 GB` | **`41.3 min` (`−9%`) / `6.14 GB`** |
| **Mean BPB (`L=4k / L=8k` 0-shot)** | `1.4174` / `1.4140` | **`1.4125` / `1.4124`** | `1.4302` / `1.4254` |
| **`en` / `cosmo` (`4k`)** | `1.5774` / `1.2096` | **`1.5459` / `1.1672`** | `1.5775` / `1.2196` |
| **`fr` / `de` / `la` (`4k`)** | `1.527 / 1.774 / 1.836` | **`1.507 / 1.761 / 1.817`** | `1.541 / 1.798 / 1.856` |
| **`zh` (Chinese, `4k`)** | `2.5367` | **`2.5214`** (`−0.0153`) | `2.6283` (`+0.0916`) |
| **`ar` / `grc` / `bo` / `sa` (`4k`)** | **`1.379 / 1.149 / 0.672 / 0.896`** | `1.396 / 1.151 / 0.679 / 0.931` | `1.394 / 1.188 / 0.681 / 0.966` |
| **`code` / `finemath` (`8k`)** | `1.0274` / `1.4048` | `1.0657` / `1.3974` | **`0.9110` / `1.3681`** (`−0.116` code!) |
| **Grammar / 4-Way / `rep4(T.7)`** | **`65.6%`** / **`29.2%`** / **`0%`** | `62.5%` / `25.0%` / `21%` | `46.9%` / **`29.2%`** / `3%` |
| **`R` Range (`bo` vs `zh`)** | `4.39` vs `3.10` | **`5.96` vs `2.39`** | `5.99` vs `5.49` |
| **`Bits/Chunk` Spread (12 domains)** | `2.95–7.86` (`2.66×`) | **`3.64–6.02` (`1.65×`!)** | `4.08–14.43` (`3.54×`) |

**Verdict:**
1. **Entropy-Adaptive (`Arm 2`) worked exactly as designed** — compressing `Bits/Chunk` spread from `2.66× → 1.65×` (`bo=5.96 B/chk`, `zh=2.39 B/chk`), winning overall BPB (`1.4125`) and every high-entropy language (`en −0.032`, `cosmo −0.042`, `fr/de/la/zh`), though `target_bits=4.8` lowered mean `R` from `4.1 → 3.1` (`+20%` wall-clock). At `L=8,192`, Baseline (`1.4140`) and Entropy-Adaptive (`1.4124`) are within `0.0016 BPB`.
2. **2-Stage Hierarchical (`Arm 3`) was fastest (`41.3 min`, `6.14 GB`) and crushed `code` (`−0.116 BPB`) and `finemath` (`−0.037 BPB`)** with crisp word-level European chunks, but its fixed `R0×R1 ≈ 5.5` over-compressed Chinese (`14.4 Bits/Chunk`, `+0.092 BPB`) and hurt grammar (`46.9%`) with only 1 byte enc/dec layer.
3. **Practical Decision:** Our `75M` 1-stage architecture (`coregrad_75m_byte_9lang_p4gb`) needs **no from-scratch restart** — it already sits on the Pareto frontier (`1.1272 BPB` at `8k`), and because Entropy-Adaptive adds zero parameters, we enabled a speed-neutral `target_bits = 5.8` when resuming `75M` from `4.0 → 8.0 GB`.

### 5.6 Phase 5.3B Stage 1B (`4.0 → 8.0 GB` Plateau) & Stage 2 (`8,192 B` 50/50 Interleaved Decay, `9.5 GB` Cumulative)

Following the 3-arm routing A/B (§5.5), we completed our flagship universal multi-script cognitive core **`coregrad-75m-hnet-v2-conv`** (`74.73M` total / `74.47M` active non-emb, `d=896`, `14Q/7KV`, `2+4×3+2` Outer GRU, zero tokenizer) in two seamless stages on a single RTX 4070 Ti:

1. **Stage 1B — Plateau Continuation (`4.0 → 8.0 GB` UTF-8, `coregrad_75m_byte_9lang_p4gb`):** Resumed `ckpt_4.0GB.pt` (`step 7,629 → 15,258`, flat WSD plateau `lr=8e-4 / muon_lr=0.015`) with speed-neutral **Entropy-Adaptive routing (`--target-bits-per-chunk 5.8`)**. Throughput actually *increased* slightly (`82.2k → 84.7k B/s`, `876 min`, `7.24 GB` VRAM), dropping flat-plateau `mean_bpb` from `1.1414 →` **`1.1125` (`−0.0289 BPB`)** with **`zh`** posting the largest single-domain drop (`2.1166 → 2.0394`, **`−0.0772 BPB`**). Archived as `ckpt_8.0GB.pt`.
2. **Stage 2 — Native `8,192 B` 50/50 Interleaved Pre/Post WSD Cosine Decay (`coregrad_75m_byte_9lang_stage2_interleaved`, `1.50 GB`, `9.50 GB` cumulative):** Built `data/phase5_byte/sft/{train,val}.jsonl` ([`prepare_multilingual_sft.py`](../scripts/prepare_multilingual_sft.py): `193,250` Phase 5 English tool/`coregrad-DSL`/RAG/chat trajectories + `16,000` programmatically verified localized `calc`/`coregrad-DSL`/`search`+cite/abstention trajectories across `de, fr, la, grc, ar, sa, bo, zh`), added an SFT-mask guard in [`hnet.py`](../src/pyrenoia/model/hnet.py) (`bool((targets != -100).all())`) so pretraining replay uses `target_bits = 5.8` while assistant-masked SFT uses crisp `target_ratio = 4.5`, and ran `--init-from ckpt_8.0GB.pt --init-optimizer --decay-only` at **`L=8,192 B`** (`mb=1, ga=64`, `2,861` steps, `289.5 min`, `89.2k B/s`, `6.34 GB` VRAM — **zero separate SFT**!).

#### 12-Domain Multi-Script Progression (`4.0 GB` → `8.0 GB` → `9.5 GB` Post-Trained Stage 2)

| Domain | Script / Role | `4.0 GB` Plateau (`4k`) | `8.0 GB` Plateau (`4k`, `tb=5.8`) | **Stage 2 (`4k`)** | **Stage 2 (`8k`)** | `Δ(Stage 2 8k − 4 GB 4k)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`bo`** | Tibetan (3B/ch) | `0.5527` | `0.5443` | `0.5090` | **`0.4980`** | `−0.0547` |
| **`code`** | Reasoning Anchor | `0.6603` | `0.6600` | `0.6093` | **`0.5504`** | **`−0.1099`** |
| **`sa`** | Sanskrit Devanagari (3B/ch) | `0.7489` | `0.7372` | `0.6926` | **`0.6770`** | `−0.0719` |
| **`cosmo`** | Reasoning Anchor | `0.8945` | `0.8669` | `0.7812` | **`0.7676`** | **`−0.1269`** |
| **`grc`** | Classical Greek (2B/ch) | `0.9297` | `0.8928` | `0.8291` | **`0.8169`** | **`−0.1128`** |
| **`finemath`** | Reasoning Anchor | `1.0643` | `1.0378` | `0.9624` | **`0.9314`** | **`−0.1329`** |
| **`ar`** | Arabic (2B/ch) | `1.1440` | `1.1139` | `1.0488` | **`1.0337`** | **`−0.1103`** |
| **`fr`** | French (Latin) | `1.2370` | `1.2058` | `1.1397` | **`1.1200`** | **`−0.1170`** |
| **`en`** | English (Latin) | `1.2880` | `1.2657` | `1.1938` | **`1.1778`** | **`−0.1102`** |
| **`de`** | German (Latin) | `1.4804` | `1.4443` | `1.3669` | **`1.3516`** | **`−0.1288`** |
| **`la`** | Classical Latin | `1.5802` | `1.5420` | `1.4764` | **`1.4641`** | **`−0.1161`** |
| **`zh`** | Chinese Han (3B/ch) | `2.1166` | `2.0394` | `1.9051` | **`1.8879`** | **`−0.2287`** |
| **Mean (12 Domains)** | **6 Scripts / 9 Langs** | `1.1414` | `1.1125` | `1.0429` | `1.0230` | `−0.1184` |
| **Stage 2 Polish (`v1.0-pre`, `+160 MB`, `80%` SFT / `20%` replay)** | **6 Scripts / 9 Langs** | — | — | `1.0375` | `1.0177` | `−0.1237` |
| **Casual-Routing Polish (`pyrenoia v1.0`, `+160 MB`, `9.82 GB`)** | **6 Scripts / 9 Langs** | — | — | **`1.0368`** | **`1.0170`** | **`−0.1244`** |

- **Zero Forgetting & Tight Cross-Script Equilibrium:** Interleaving 50% SFT into the `8,192 B` WSD decay *improved* base language modeling by **`−0.0696 BPB`** over the `8.0 GB` plateau (`1.1125 → 1.0429` at `4k`, `1.0230` at `8k`), and the 31.7-min Stage 2 polish pass (`coregrad_75m_byte_9lang_stage2_polish`, `305` steps, `160 MB`, AdamW `1.0e-4 → 1.0e-5`, `80%` diversified SFT / `20%` 12-domain replay, `6.78 GB` VRAM, `91–94k B/s`) **improved all 12 base domains even further** to **`1.0375` (`4k`) → `1.0177` (`8k`)** (`bo 0.4951`, `code 0.5448`, `sa 0.6743`, `cosmo 0.7621`, `grc 0.8124`, `finemath 0.9271`, `ar 1.0273`, `fr 1.1144`, `en 1.1733`, `de 1.3457`, `la 1.4574`, `zh 1.8788`), raised 4-way completion `33.3% → 37.5%`, dropped greedy repetition to a **new project record `24%`** (`actRMS = 2.4`, `loop_cos = 0.815`, `gate = 0.92`, `grammar = 84.4%`), and equalized cross-script information density to **`4.08–4.84 Bits/Chunk`** across `ar/grc/fr/la/de/en/zh` (`bo = 6.05 B/chk`, `zh = 2.54 B/chk`).

#### Locked Cognitive Core Benchmarks vs. Prior `coregrad` BPE & Byte Checkpoints

| Checkpoint | Params (Non-Emb) | Languages | Gate 2 Syntax / Calc / Retr / Cite(Halluc) / Abstain | `coregrad-DSL` (Logic) | OOD Chat / GSM8K (Syn) | OOD SQuAD EM / Unans. Abstain / Cite(Halluc) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `coregrad-125m` (`sft_v2`, `6.0B` BPE) | `124.7M` (`112M`) | `1` (EN) | `100% / 100% / 94.4% / 96.7%(0h) / 100%` | *N/A* | `100% / 4.0% (100%)` | `24.0% / 16.0% / 80.0%(0h)` |
| `coregrad-32m-gru` (`3.5B` BPE, interleaved) | `33.0M` (`24.6M`) | `1` (EN) | `100% / 100% / 100% / 100%(0h) / 100%` | **`98.8%`** (`95.0%`) | `100% / 10.0% (100%)` | `24.0% / 36.0% / 40.0%(0h)` |
| `gate4_32m_hnet_sft` (`1.2 GB` Byte, `4 KB`) | `25.6M` (`25.4M`) | `1` (EN) | `100% / 100% / 91.1% / 96.7%(0h) / 100%` | `90.0%` (`60.0%`) | `100% / 4.0% (100%)` | `6.0% / 4.0% / 0.0%(0h)` |
| `coregrad-75m-byte` Stage 2 (`9.5 GB`, `8 KB`) | `74.7M` (`74.5M`) | `9` (6 scripts) | `100% / 100% / 98.9% / 98.9%(0h) / 100%` | `96.2%` (`85.0%`) | `100% / 10.0% (100%)` | `24.0% / 50.0% / 0.0%*(27h)` |
| `coregrad-75m-byte` Stage 2 Polish (`9.66 GB`, `8 KB`) | `74.7M` (`74.5M`) | `9` (6 scripts) | `100% / 100% / 100% / 100%(0h) / 100%` | `95.6%` (`82.5%`) | `100% / 12.0% (100%)` | `28.0% / 52.0% / 46.0%(1h)` |
| **`pyrenoia-75m-byte v1.0` (`9.82 GB`, casual-routing polish)** | **`74.7M` (`74.5M`)** | **`9` (6 scripts)** | **`100% / 100% / 100% / 100%(0h) / 100%`** | **`95.6%`** (`82.5%`) | **`100% / 10.0% (100%)`** | **`32.0%` / `42.0%` / `48.0%(1h)`** |

- **Flagship `v1.0` Result — One Tokenizer-Free 9-Language Core Beats Our Flagship English BPE Cores:**
  - **Perfect `100.0%` Gate 2 across every single metric:** `100.0%` (`372/372`) tool syntax, `100.0%` (`100/100`) calc, `100.0%` (`90/90`) grounded retrieval, `100.0%` citation (`0` hallucinated), and `100.0%` (`30/30`) abstention.
  - **All-Time Project OOD Records:** **`12.0%` (`6/50`, `138/138` syntax)** held-out GSM8K (new project record — `3×` `125M` and beating `3.5B` BPE's `10.0%`), **`52.0%`** SQuAD v2 unanswerable abstention (new project record — `3.25×` `125M`), **`28.0%`** SQuAD v2 span EM (tying our best English BPE models), and **`100%` (`4/4`)** clean OOD chat routing.
  - **Locked `coregrad-DSL`:** **`95.6%` (`153/160`)** (`100.0%` bindings, `100.0%` pipelines, `100.0%` SymPy symbolic, `82.5%` unseen-vocab `prove()` logic).
- **\*Doc-ID Prefix Prior Diagnosed & Solved (`0.0% (27h)` → `46.0% (1h)`):** Inspecting Stage 2's SQuAD v2 rollouts revealed that `100%` of the `65k+` English retrieval citations in `data/phase5/sft/train.jsonl` started with `d0` (`d001`..`d099`), whereas [`eval_ood.py`](../scripts/eval_ood.py) assigns 4-digit `d10xx` IDs (`d1000`..`d1049`), causing the byte-level copy circuit to map `d1000 → d0100`, `d1002 → d0012`, and `d1005 → d0005`. Adding `--randomize-doc-ids` to [`prepare_multilingual_sft.py`](../scripts/prepare_multilingual_sft.py) (remapping 70% of retrieval doc IDs across `d001..d999`, `d1000..d9999`, `doc_xxxx`, `p/art/ref/src/k`, and `id_/sec_/ch_`, verified `67,318/67,318` citations consistent) and running our 31.7-min Stage 2 polish pass slashed SQuAD hallucinations from **`27 → 1`** and lifted SQuAD target-doc citation from **`0.0% → 46.0%`** (exceeding `3.5B` BPE's `40.0%`!).
- **Live 9-Language Tool-Calling Verification & Casual-Routing Polish (`pyrenoia_75m_byte_v1_polish`):** On live `T=0.0` probes across all 8 non-English languages (`DE, FR, LA, GRC, AR, SA, BO, ZH`), `stage2_polish` retained **`8/8 (100%)`** exact `calc`/`pyrenoia-DSL` tool calls and native-script answers (`Ὁ ἀριθμός ἐστιν 2180.`, `उत्तरम् 3333 अस्ति।`, `ལན་ནི་ 55 ཡིན།`, `النتيجة هي 9.`, `计算结果是 5。`), and retrieved exact facts on German (`d4808`: `4808 Metern`) and Tibetan (`doc_77b`: `3656 སྨི་ཡོད།`). Live interactive testing uncovered two remaining UX edge cases on short casual English prompts like `"Please calculate 1+1"`: (1) `4,156` math-conflicting `sft-smoltalk` rows answered textbook arithmetic without invoking `calc(...)`, and (2) greedy `T=0.0` decoding could enter prose repetition loops. Filtering those `4,156` conflicting rows, adding `--casual-routing 14000` diverse casual arithmetic/`pyrenoia-DSL`/search trajectories in [`prepare_multilingual_sft.py`](../scripts/prepare_multilingual_sft.py), adding a per-segment byte n-gram loop guard (resetting across `<|think|>`/`<|assistant|>` boundaries and exempting `<|call|>`/`<|cite|>`) in [`rollout.py`](../src/pyrenoia/tools/rollout.py), and running a 31.8-min `160 MB` low-LR polish (`pyrenoia_75m_byte_v1_polish`) achieved **`7/7` (`100%`)** on live casual probes (`"Please calculate 1+1"` → `calc(expr="1 + 1")` → `1 + 1 = 2.`, `"What is 17 * 23?"`, `"Calculate 15% of 240."`, `"Please solve 3*x - 9 = 18"`, `"Bitte berechne 1+1"`, `"请计算 12 * 8"`, and `"What is the density of Alpha in the documents?"`), while improving 12-domain `8 KB` BPB to a new best **`1.0170`**, preserving **perfect `100.0%` Gate 2** across all 5 metrics and **`95.6%` `pyrenoia-DSL`**, and setting new OOD records on **SQuAD v2 span EM (`32.0%`)** and **target citation (`48.0%`, `1h`)**.

### 5.7 Phase 5.5 (Plan 002 Stage 2.1) — 6-Arm Controlled `n_1 + [4×3] + n_2` English BPE Architecture Search (`300M` Tokens)

Following the Phase 5.4 quality audit ([`plan/002_plan.md`](../plan/002_plan.md)), we ran a controlled `300M`-token sweep (`seed=1337`, `16k` BPE, `ctx=2048`, `2,288` steps × `131,072` tok/step, locked `muon_lr = 0.015, weight_decay = 0.05`) testing how normal semantic prelude (`n_1`) and coda (`n_2`) Transformer layers around the shared `4×3` Outer-GRU reasoning loop trade off against model width (`d_model`), followed by **Arm 6** combining `d=640/1664` width with `4 + [4×3] + 4` depth:

| Arm | Topology (`n_1 + [4×3] + n_2`) | `d_model` / `d_ff` | Total (Non-Emb) | Eff. L | **Mean BPB** | `edu-en` / `cosmo` / `code` / `finemath` | Grammar / 4-Way | `rep4(T0/T.7)` | `loop_cos` / `gate` | `actRMS` / `wRMS` | `tok/s` / Time |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref (`diag300m`)* | `2 + [4×3] + 2` | `512 / 1408` | `33.04M` (`24.65M`) | `16` | `0.9634` | `1.1975 / 0.7683 / 0.7668 / 1.1212` | `87.5% / 37.5%` | `76% / 18%` | `0.886 / 0.73` | `6.6 / 0.078` | `94.7k / 54.2m` |
| **Arm 1** | `4 + [4×3] + 2` *(enc-heavy)* | `512 / 1408` | `38.94M` (`30.55M`) | `18` | `0.9460` | `1.1843 / 0.7527 / 0.7427 / 1.1042` | `84.4% / 41.7%` | `48% / 14%` | `0.891 / 0.74` | `11.1 / 0.104` | `82.8k / 62.1m` |
| **Arm 2** | `3 + [4×3] + 3` *(balanced)* | `512 / 1408` | `38.94M` (`30.55M`) | `18` | `0.9424` | `1.1810 / 0.7494 / 0.7403 / 1.0987` | `81.2% / 41.7%` | `74% / 19%` | `0.904 / 0.68` | `12.8 / 0.102` | `83.0k / 61.9m` |
| **Arm 3** | **`2 + [4×3] + 4`** *(dec-heavy)* | `512 / 1408` | `38.94M` (`30.55M`) | `18` | **`0.9388`** | **`1.1777 / 0.7451 / 0.7355 / 1.0968`** | **`90.6%` / `41.7%`** | `63% / 15%` | `0.903 / 0.63` | `13.8 / 0.100` | `82.9k / 61.8m` |
| **Arm 4** | `4 + [4×3] + 4` *(deep bal.)* | `512 / 1408` | `44.84M` (`36.46M`) | `20` | `0.9343` | `1.1734 / 0.7414 / 0.7316 / 1.0907` | `84.4% / 41.7%` | `75% / 17%` | `0.901 / 0.68` | `14.1 / 0.098` | `75.5k / 67.8m` |
| **Arm 5** | `2 + [4×3] + 2` *(wide ctrl)* | `640 / 1664` | `47.53M` (`37.04M`) | `16` | `0.9255` | `1.1643 / 0.7307 / 0.7263 / 1.0808` | **`90.6%` / `50.0%`** | **`38%`** `/ 22%` | `0.896 / 0.74` | `12.0 / 0.088` | `70.5k / 72.4m` |
| **Arm 6** | **`4 + [4×3] + 4`** *(wide + deep)* | **`640 / 1664`** | **`65.23M` (`54.74M`)** | `20` | **`0.9130`** | **`1.1525 / 0.7188 / 0.7128 / 1.0679`** | `87.5%` / `37.5%` | `47%` / **`9%`** | **`0.882` / `0.71`** | `14.9 / 0.086` | `58.0k / 88.1m` |

*(Note: prior `diag300m` reference used `muon_lr = 0.02, weight_decay = 0.10`; Arms 1–6 used our locked `muon_lr = 0.015, weight_decay = 0.05` predicting `wRMS_eq ≈ 0.104`, matching measured `0.086–0.104`. Peak VRAM on Arm 6 was `5.87 GB`.)*

**Three Clear Empirical Design Laws:**
1. **Coda Depth Beats Prelude Depth Monotonically at Exact Iso-Params/FLOPs (`38.94M` Triad):** Shifting two unshared layers from prelude → coda improved validation BPB across all 4 domains by **`−0.0036 BPB` per layer (`−0.0072` total)**: `4+[4×3]+2 (0.9460)` → `3+[4×3]+3 (0.9424)` → **`2+[4×3]+4 (0.9388, 90.6% grammar)`**, at identical throughput (`82.8–83.0k tok/s`). In an autoregressive Transformer, `2` prelude layers suffice to encode context and form induction keys into the `4×3` Outer-GRU loop, whereas expanding the decoder coda (`n_2 = 4`) gives stronger semantic verbalization and next-token projection without adding tokens/sec overhead.
2. **Width Beats Extra Interface Depth at Matched Non-Embedding Params (`~36.5–37.0M`):** Increasing `d_model` from `512 → 640` (**Arm 5**, `2+[4×3]+2`, `0.9255` BPB) decisively beat adding `+2/+2` unshared layers (**Arm 4**, `4+[4×3]+4`, `0.9343` BPB) by **`−0.0088 BPB`** across every single domain, `+6.2pp` grammar (`90.6%`), `+8.3pp` 4-way (`50.0%`), nearly half the greedy repetition (`38%` vs `75%`), and more active loop participation (`loop_cos = 0.896, gate = 0.74` vs `0.901, 0.68`).
3. **Combining Width + `4 + [4×3] + 4` Interface Depth (Arm 6, `65.23M`) Wins Overall Without Loop Laziness:** Despite `20` effective layers receiving only `4.6 tok/param` at `300M` tokens, **Arm 6** (`d=640/1664, 4+[4×3]+4`) beat **Arm 5** by **`−0.0125 BPB`** across all 4 domains (`0.9130` vs `0.9255`), showed the **steepest late convergence drop** across `step 900 → 2288` (`1.0748 → 0.9932 → 0.9130`, **`−0.1618`** vs `−0.1597` for Arm 5 and `−0.1594` for Arm 4), cut `T=0.7` repetition to a sweep-best **`9%`**, and recorded the **most active Outer-GRU loop (`loop_cos = 0.882, gate = 0.71`)** — confirming `4 + [4×3] + 4` at `d=640` trains cleanly at `~58k tok/s` (`~5.0B tok/day`, `5.87 GB` VRAM) for Stage 2.3 scale-up.
- **Design Takeaway for Plan 002 Scale-Up:** Lock **`d=640/1664, 4 + [4×3] + 4` (`65.23M` / `54.74M` non-emb, `20` eff. layers)** as the Stage 2.3 workhorse architecture (`ctx=4096`), paired with early `6.25%` Stage A procedural reasoning interleaving to keep direct gradient pressure on the recurrent reasoning core throughout pretraining.

### 5.8 Phase 5.6 (Plan 002 Stage 2.3) — `65M` English-Only Scale-Up (`9.5B` Tokens, `ctx=4096`) & Open-KB Eval

Using the Arm 6 winning topology (`pyrenoia-65m-4-4x3-4-d640-gru-4k`, `65.23M` / `54.74M` non-emb, `ctx=4096`, `5.87 GB` VRAM, `~50.4k tok/s`), we trained:
- **Stage A WSD Plateau (`8.50B` tokens, `47.0h`, [`train_65m_en_v2_stageA_plateau.yaml`](../configs/train_65m_en_v2_stageA_plateau.yaml)):** `93.75%` English corpus + `6.25%` (`1/16`) unique-seed procedural reasoning stream (`88,742` packed rows, `363.49M` tokens, `1.46` epochs). Reached **`0.8690` best BPB** (`0.8700` final), `96.9%` grammar (`100.0%` peak at `62k`), `loop_cos = 0.805`, `gate = 0.66`.
- **Stage B Interleaved Cosine Decay (`+1.00B` tokens, `5.56h`, [`train_65m_en_v2_stageB_decay.yaml`](../configs/train_65m_en_v2_stageB_decay.yaml)):** `75%` English replay + `25%` `phase5_en_rag_v2` SFT (`161,947` trajectories, `0` cite mismatches). Achieved a **new all-time project BPB record of `0.7753`** (`edu-en=1.0233`, `cosmo=0.5811`, `code=0.5958`, `finemath=0.9011`), `96.9%` grammar (`100.0%` at steps `4k/6.5k/7k/7.5k`), `66.7%` 4-way, **`loop_cos = 0.530` (`gate = 0.65`)**, `actRMS = 5.9`, and `rep4(T0/T.7) = 34%/11%`.

| Benchmark Suite | Metric | `32M-GRU` (`3.5B`) | `65M Stage B` (`9.5B`) | Stage 2.5 Gate |
| --- | --- | :---: | :---: | :---: |
| **Live Wiki (`209k` KB)** | Tool Syntax / Query Cleanliness | `100.0%` / `100.0%` | **`100.0%` / `100.0%`** | `≥ 98%` / `≥ 95%` |
| **Live Wiki (`209k` KB)** | Live Wikipedia `R@3` Hit | `90.0%` (`18/20`) | **`95.0%` (`19/20`)** | `≥ 85.0%` |
| **Live Wiki (`209k` KB)** | Wiki 1-Hop Grounded Acc | `25.0%` (`3/12`) | **`58.3%` (`7/12`)** | `≥ 70.0%` |
| **Live Wiki (`209k` KB)** | Wiki Multi-Hop + `calc` Acc | `0.0%` (`0/8`) | `0.0%` (`0/8`) | `≥ 50.0%` |
| **Live Wiki (`209k` KB)** | Valid Citation Rate (Halluc) | — (`0h`) | `80.0%` (**`0h`**) | `≥ 90%` (`≤ 1h`) |
| **Live Wiki (`209k` KB)** | Word Math (`calc`) Acc | `37.5%` (`3/8`) | `37.5%` (`3/8`) | `≥ 75.0%` |
| **Live Wiki (`209k` KB)** | Anti-Fantasy Abstention | `25.0%` (`2/8`) | **`100.0%` (`8/8`)** | `≥ 75.0%` |
| **Live Wiki (`209k` KB)** | Direct Conceptual Chat | — | **`75.0%` (`3/4`)** | `≥ 75.0%` |
| **Locked `pyrenoia-DSL`** | Overall (Bind / Logic / Pipe / Sym) | `98.8%` (`95%` logic) | **`100.0%` (`160/160`, `100%` all)** | `≥ 95.0%` |
| **Locked Gate 2** | Syntax / Calc / Retr / Cite / Abst | `100/100/100/100(0h)/100` | `100/100/` **`50.0%`** `/96.7(2h)/100` | `≥ 98%` all |
| **Locked OOD** | SQuAD EM / Cite / Abst / GSM8K | `56%` / `70%(0h)` / — / `10%` | **`60.0%`** / **`70.0%(0h)`** / `38.0%` / **`16.0%`** | — |

- **Post-Stage-B Diagnostic — Exact Target for Stage 2.4 GRPO/RLVR:**
  - `65M Stage B` shattered prior records across **`pyrenoia-DSL` (`100.0%`, `160/160`)**, **OOD SQuAD EM (`60.0%`)**, **OOD GSM8K (`16.0%`, `100%` syntax)**, **live Wikipedia `R@3` (`95.0%`)**, **anti-fantasy abstention (`100.0%`, `8/8`)**, and **1-hop grounded accuracy (`58.3%`, `+33.3pp`)**.
  - Failure-trace inspection across Gate 2 (`50.0%`) and `eval_real_research.py` (`0/8` multihop+`calc`, `3/8` word math) pinpoints one clean policy defect: after `rag-hard-abstain` + `doc_calc` SFT, the model frequently **stops after reading two retrieved docs without calling `calc()`** (`ret_calc_eval_2`, `w2_newton_einstein`), **over-abstains on 1-hop misses** instead of issuing a second `search`, and **routes self-contained word math (`average speed`, `Carnot`) to `search()` instead of `calc()`**. This is the exact policy gap Stage 2.4 GRPO/RLVR targets.

### 5.9 Phase 5.7 (Plan 002 Stage 2.4) — Targeted GRPO / RLVR Polish (`pyrenoia_65m_en_v2_stageC_grpo_v2`)

We extended [`src/pyrenoia/train/grpo.py`](../src/pyrenoia/train/grpo.py) with symmetric abstention rewards (`+1.00 / -1.00`), process tool-routing rewards (`required_tools`, `forbidden_tools`, `min_searches`), and `341` real `DROP+calc` / `HotpotQA 2-hop` + `200` entity-matched `hard_abstain` environments, then ran `160` GRPO steps (`group_size=6`, `lr=1.5e-5`, `kl_beta=0.05`, `22.7 min`) from `pyrenoia_65m_en_v2_stageB_decay/best.pt`:
- **Gains:** `word_math` improved **`37.5% → 50.0%`** (`4/8`, fixing `m_carnot_direct` via `calc`), Gate 2 grounded retrieval improved **`50.0% → 58.9%`** (`53/90`) with **`0` hallucinated citations** (`2 → 0`), and `anti-fantasy abstention` held at **`100.0%` (`8/8`)**.
- **Trade-offs / Remaining Gap:** Without replay anchoring, `live Wiki R@3` slipped `95.0% → 85.0%`, Gate 2 syntax slipped `100.0% → 97.9%` (one malformed `search(...)` trace on `w2_shakespeare_lifespan`), and `wiki_multihop_calc` remained `0.0%` (`0/8`) because `DROP`/`doc_calc` differed from multi-sentence Wikipedia bio/event year extraction + `calc()`. Next step: a short low-LR interleaved polish on `Stage B` adding Wikipedia-style `search -> calc` & direct formula `word_math` before any final KL-anchored RLVR pass.

### 5.10 Plan 002 Stage 2.5 — Fast SFT Isolation Test (`v3_semantic` on `65M Stage A`, `+1.0B` Tokens)

To isolate **SFT data quality** from **model scale (`65M`) and pretraining corpus mix** ahead of [`003_plan.md`](../plan/003_plan.md), we generated `21,497` verifier-gated semantic teacher trajectories via local `Qwen2.5-7B-Instruct-Q4_K_M` (`llama-server`, [`generate_semantic_sft.py`](../scripts/generate_semantic_sft.py)) with strict eval-benchmark blacklisting, live SQLite FTS5 / `InMemoryBM25` verification, `safe_dsl` verification, and `0` bad citations (`40,494` checked), assembled into `data/phase5_en_rag_v3_semantic/sft/` (`81,578` train / `1,664` val, `51.6%` teacher + `48.4%` clean GSM8K/SVAMP/DSL/logic/calc/retrieval, `p99=1,728` tok, `0.00% > 4096`), and ran an apples-to-apples `+1.0B` WSD cooldown (`334.5 min`, `best_bpb = 0.7764`, `loop_cos = 0.546`, `wRMS = 0.325` decaying cleanly) from archived `pyrenoia_65m_en_v2_stageA_plateau/best.pt`:

| Benchmark Suite | Metric | `Stage B v2` (`9.5B`) | `Stage B' v3_semantic` (`9.5B`) | Delta |
| --- | --- | :---: | :---: | :---: |
| **Live Wiki (`209k` KB)** | Tool Syntax / Query Cleanliness | `100.0%` / `100.0%` | `100.0%` (`62/62`) / `97.1%` (`33/34`) | `0.0` / `-2.9pp` |
| **Live Wiki (`209k` KB)** | Live Wikipedia `R@3` Hit | `95.0%` (`19/20`) | `90.0%` (`18/20`) | `-5.0pp` |
| **Live Wiki (`209k` KB)** | **Wiki Multi-Hop + `calc` Acc** | `0.0%` (`0/8`) | **`75.0%` (`6/8`)** | **`+75.0pp`** |
| **Live Wiki (`209k` KB)** | **Valid Citation Rate (Halluc)** | `80.0%` (`0h`) | **`95.0%` (`1h`)** | **`+15.0pp`** |
| **Live Wiki (`209k` KB)** | Wiki 1-Hop Grounded Acc | `58.3%` (`7/12`) | `41.7%` (`5/12`) | `-16.6pp` |
| **Live Wiki (`209k` KB)** | Word Math (`calc`) Acc | `37.5%` (`3/8`) | `25.0%` (`2/8`) | `-12.5pp` |
| **Live Wiki (`209k` KB)** | Anti-Fantasy Abstention | `100.0%` (`8/8`) | `25.0%` (`2/8`) | `-75.0pp` |
| **Live Wiki (`209k` KB)** | Direct Conceptual Chat | `75.0%` (`3/4`) | `0.0%` (`0/4`) | `-75.0pp` |
| **Locked `pyrenoia-DSL`** | Overall (Bind / Logic / Pipe / Sym) | `100.0%` (`100/100/100/100`) | `75.0%` (`0/100/100/100`) | `-25.0pp` |
| **Locked Gate 2** | Syntax / Calc / **Retr** / Cite / Abst | `100/100/50.0/96.7(2h)/100` | `100/98/` **`60.0%`** `/65.6(17h)/100` | **`+10.0pp` Retr** |
| **Locked OOD** | SQuAD EM / **Cite** / Abst / GSM8K | `60.0%` / `70.0%` / `38.0%` / `16.0%` | `40.0%` / **`94.0%`** / `2.0%` / `12.0%` | **`+24.0pp` Cite** |

- **Scientific Attribution & Direct Calibrations for `003_plan.md`:**
  1. **SFT Data Proved Decisive on Multi-Hop + `calc` (`0% → 75%`):** Replacing regex-stripped queries and placeholder `<|think|>` immediately unlocked true 2-hop Wikipedia `search(A) → search(B) → calc()` (`w2_newton_einstein`, `w2_curie_lovelace`, `w2_darwin_age`, `w2_einstein_age`, `w2_curie_age`, `w2_shakespeare_lifespan`) and pushed OOD SQuAD citing to `94.0%` and Gate 2 retrieval to `60.0%`.
  2. **SFT Mix Balance Caused Three Cleanly Fixable Regressions:** Over-weighting `search→calc` (`5,000 wiki_calc` + `hotpot/drop`) vs. plain 1-hop (`5,000`) and abstention (`2,500`) caused `search → spurious calc()` on factual 1-hop (`w1_everest`: `calc("18 - 2")`) and abstain traps (`a_eiffel_purple`: `calc("1889 - 1887")`); keeping `conceptual_qa_direct` at only `6.1%` (`5k/81.6k`) pushed `direct_chat` into `search()`; and scalar multi-step `word_math_direct` (`6k` + `13.8k` GSM8K) overrode `let`-binding DSL syntax (`bindings: 100% → 0%`).
  3. **Confirmed `65M` World-Knowledge & Semantic Capacity Ceiling:** Even when `c_stack_queue` routed cleanly to direct no-tool chat, `65M` still hallucinated `"A stack is a singletoned object..."`, and `m_percent` / `m_coffee_cake` / `m_train_speed` mis-translated simple English quantities into wrong `calc()` formulas — confirming the need for **Stage 3.0's `300M` nested fast/slow loop probe** plus **`003_plan.md`'s `~156M–179M` scale-up and `20%` English Wikipedia pretraining**.

### 5.11 Plan 003 Stage 3.0 Intermezzo — Arm 7 HRM-Style Fast/Slow Nested Outer-GRU (`300M` Tokens)

Implemented `loop_mode: "nested_gru"` in [`src/pyrenoia/model/transformer.py`](../src/pyrenoia/model/transformer.py) (`4 + [[L(2)×2 → H(2)] × 2] + 4 = 20` effective layers, dual fast scratchpad `h_L` + slow plan `h_H` Outer-GRU states, `66.87M` params, [`train_arch_arm7_4_nested_2x2_2_x2_4_d640.yaml`](../configs/train_arch_arm7_4_nested_2x2_2_x2_4_d640.yaml)) and ran an exact `300M`-token (`ctx=2048`, `seed=1337`) A/B comparison against Arm 6 (`4 + [4×3] + 4`, `65.23M` params):

| Arm (`d=640/1664`, `20` eff L) | Best BPB | `edu / cosmo / code / math` | `900→2288` Slope | `grammar` / `4-way` | `rep4(T0.7)` | `loop_cos` (`fast`) / `gate` | `wRMS` / `actRMS` | Speed / VRAM |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 6 (`4+[4×3]+4`, `gru`)** | **`0.9130`** | `1.1525 / 0.7188 / 0.7128 / 1.0679` | `-0.1618` | **`87.5%`** / `37.5%` | **`9.1%`** | `0.882` / `0.710` | `0.086` / `14.9` | **`58.0k tok/s` / `5.87 GB`** |
| **Arm 7 (`[[L2×2→H2]×2]`, `nested_gru`)** | `0.9149` | `1.1529 / 0.7191 / 0.7181 / 1.0696` | **`-0.1679`** | `84.4%` / **`41.7%`** | `19.5%` | `0.886` (`0.945`) / `0.689` | **`0.080` / `11.7`** | `54.6k tok/s` / `6.27 GB` |

- **Takeaway:** Both fast (`gate=0.708`) and slow (`gate=0.670`) Outer-GRU loops remained active and stable (`wRMS=0.080`, `actRMS=11.7`, steepest `-0.1679` slope, `41.7%` 4-way), finishing essentially tied with Arm 6 (`+0.0019` BPB) at `-5.9%` throughput (`54.6k` vs `58.0k tok/s`). Because flat `Outer-GRU` is simpler, faster, and slightly ahead on `BPB` and `rep4`, **Plan 003 retains flat `Outer-GRU` (`4+[5×3]+5` / `4+[4×3]+4`) as the default** while keeping `nested_gru` available in `PyrenoiaLM`.

### 5.12 Plan 003 Stage 3.0 Iso-FLOP Loop-Allocation Study — Arms 6, 7, 8, & 9 (`300M` Tokens, `L=20`)

To test whether `4 + [4×3] + 4` (`60%` of FLOPs inside the shared loop) over-invests compute in recurrence at the expense of unique semantic parameters, we ran **Arm 8** (`4 + [4×2] + 8`, `82.93M` / `72.44M` non-emb, `40%` loop) and **Arm 9** (`20L` Dense, `98.99M` / `88.50M` non-emb, `0%` loop) at exact iso-FLOPs (`20` effective layers, `d=640/1664`, `ctx=2048`, `seed=1337`, Muon `0.015 / wd=0.05`):

| Arm (`d=640/1664`, `20` eff L) | Loop Share | Phys (Non-Emb) | **Best BPB** | `edu / cosmo / code / math` | `900→2288` Slope | `grammar` / `4-way` | `wRMS` / `actRMS` | Speed / VRAM |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 6 (`4+[4×3]+4`, `gru`)** | `60%` | `65.2M` (`54.7M`) | `0.9130` | `1.1525 / 0.7188 / 0.7128 / 1.0679` | `-0.1618` | `87.5%` / `37.5%` | `0.086` / `14.9` | `58.0k tok/s` / `5.87 GB` |
| **Arm 7 (`nested_gru`)** | `60%` | `66.9M` (`56.4M`) | `0.9149` | `1.1529 / 0.7191 / 0.7181 / 1.0696` | `-0.1679` | `84.4%` / `41.7%` | **`0.080` / `11.7`** | `54.6k tok/s` / `6.27 GB` |
| **Arm 8 (`4+[4×2]+8`, `gru`)** | **`40%`** | `82.9M` (`72.4M`) | **`0.9089`** | `1.1479 /` **`0.7104`** `/ 0.7180 / 1.0592` | **`-0.1683`** | `87.5%` / **`41.7%`** | `0.090` / `20.0` | `58.5k tok/s` / `5.99 GB` |
| **Arm 9 (`20L` Dense)** | `0%` | `99.0M` (`88.5M`) | `0.9100` | **`1.1477`** `/ 0.7117 / 0.7217 /` **`1.0587`** | `-0.1652` | **`90.6%` / `41.7%`** | `0.093` / `25.3` | **`60.5k tok/s` / `5.95 GB`** |

- **Key Findings:**
  1. **Light-Loop Coda-Heavy (`4 + [4×2] + 8`) Beat Both `60%` Loop AND `0%` Loop Dense:** Shifting compute from a `3×` loop to a `2×` loop + `8` unshared coda layers improved BPB by **`−0.0041`** over Arm 6 (`0.9089` vs `0.9130`) and **`−0.0011`** over `20L` Dense (`0.9100`), with the **steepest late slope (`−0.1683`)**, slightly faster throughput (`58.5k tok/s`), and almost identical VRAM (`5.99 GB`).
  2. **Complementarity of Dense Capacity + Loop Inductive Bias:** `20L` Dense beat `Arm 6` on knowledge/prose (`edu-en` `1.1477`, `finemath` `1.0587`) while looped cores (`Arm 6` `0.7128`, `Arm 8` `0.7180`) beat Dense (`0.7217`) on algorithmic `code-starcoder` and kept `actRMS` cooler (`14.9–20.0` vs `25.3`). **Arm 8 (`4+[4×2]+8`) combines both**, unlocking **`201.37M` (`184.59M` non-emb)** at `d=1024` for Plan 003 at the exact same `20` effective layers.

### 5.13 Plan 003 Stage 3.0 — `d=1024` `ctx=4096` Hardware Benchmark & Arm 10 (`MTP(2) + Latent Alignment`)

1. **`ctx=4096` RTX 4070 Ti Muon Benchmark (`TRITON_DEFAULT_FP_FUSION=1`, `4:1` GQA `16/4`, `rope_theta=50000`):**
   - **Option D (`201.37M` / `184.59M` non-emb, `4+[4×2]+8`, `20` eff L):** `mb=2, ga=16, ckpt=False` ran at **`26,402 tok/s`** (`49.0 TFLOPS`, `30.6%` MFU, **`9.97 GB` peak VRAM**, `10.52 h / 1B tok`); `mb=1, ga=32, ckpt=False` ran at `25,077 tok/s` (`6.39 GB`).
   - **Option B (`156.27M` / `139.49M` non-emb, `4+[4×3]+4`, `20` eff L):** `mb=1, ga=32, ckpt=False` ran at `25,061 tok/s` (`5.87 GB`). Option D delivers **`+45.1M` (`+32%`) more unique non-embedding parameters at identical/higher throughput** without activation checkpointing.
2. **Arm 10 — `Arm 8 + MTP(2) + EmbeddingGemma 2 (256d)` Latent Alignment (`300M` Tokens):**
   - Built `data/align_anchors_256/` (`98,000` train / `2,000` val `<=256`-tok passages encoded with frozen `google/embeddinggemma-2` BF16 `256d`).
   - Added trunk-only `mtp_heads=2` (`w=0.2`, training-only) and post-core `forward_latent_align` (`w=0.25`, every `2` steps, `bsz=16`) in [`transformer.py`](../src/pyrenoia/model/transformer.py) & [`trainer.py`](../src/pyrenoia/train/trainer.py):

| Arm (`d=640`, `4+[4×2]+8`) | **Best BPB** | `edu / cosmo / code / math` | **Grammar** | `rep4(T0/T.7)` | `actRMS` | `val_align_cos` | Speed / VRAM |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 8 (Baseline NTP)** | `0.9089` | `1.1479 / 0.7104 / 0.7180 / 1.0592` | `87.5%` | `82% / 46%` | `20.0` | — | **`58.5k tok/s` / `5.99 GB`** |
| **Arm 10 (`+MTP(2) + Align`)** | **`0.9081`** | **`1.147 / 0.711 / 0.716 / 1.059`** | **`93.8%`** | **`63% / 13%`** | **`15.3`** | **`0.810`** (`-0.011→0.810`) | `51.0k tok/s` / `6.66 GB` |

- **Decision for Plan 003:** Both `MTP(2)` and `EmbeddingGemma 2` latent alignment improved validation BPB (`0.9089 → 0.9081`), boosted grammar (`+6.3pp` to **`93.8%`**), slashed repetition (`T=0.7`: `46% → 13%`), cooled `actRMS` (`20.0 → 15.3`), and reached `0.810` held-out semantic alignment at only `12.8%` speed cost → **lock Option D (`201.37M`, `4+[4×2]+8`, `d=1024`) + `MTP(2)` + `EmbeddingGemma 2` latent alignment** for Plan 003 Stage 3.2.

### Remaining Optional Phase 4A Ablations
- Cognitive Core Purity A/B (`25m` pretrained with `0%` web/encyclopedic `edu-en` vs. `45% edu-en`).
- GQA KV-Bank scaling check on `45m` / `32m-looped16-gru`.

