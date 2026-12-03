# `coregrad` — Project Plan

> **Goal:** Build, train, and systematically essentialize a compact, tokenizer-free **multilingual cognitive core** LLM (`coregrad-Byte`) from scratch on a single consumer GPU (RTX 4070 Ti, 12 GB VRAM) — combining the clean, readable engineering ethos of `micrograd` / `nanoGPT` with the thesis that a tiny `~75M` model can master **multi-script language, reasoning, and tool use** while outsourcing **world and personal knowledge** to external local retrieval.
>
> **Open-First Design (MIT License):** All public flagship checkpoints use **exclusively public, openly licensed datasets**. Every script, benchmark, training recipe, and resulting model checkpoint can be published and reproduced without restriction. Personal/private multilingual libraries work out of the box at **inference time** via local hybrid retrieval (`EmbeddingGemma 2` + script-aware BM25), with a guided local adaptation workflow (`Stage 3.3`) for optional private continual training strictly outside git.

---

## 1. Guiding Principles & Scope

1. **Cognitive Core over World Encyclopedia:** A 10M–150M parameter model cannot and should not memorize an encyclopedia. Its limited parameter budget should be dedicated to linguistic coherence, problem decomposition, logical control flow, knowing when it lacks information, calling tools accurately, and synthesizing cited answers from retrieved context.
2. **100% Public & Reproducible Core (Phases 0–5):** All pretraining, mid-training, SFT, synthetic generation, and evaluation artifacts are built strictly from public open datasets so the entire repository and trained weights can be shared openly.
3. **English-First Validation → Tokenizer-Free Universal Multi-Script Core:** Phases 0–5.2 validated the cognitive-core thesis, looped Outer-GRU architecture, `coregrad-DSL`, and interleaved WSD training in English (`16k` BPE). Phase 5.3 replaced the fixed BPE vocabulary with raw UTF-8 **H-Net dynamic patching (`coregrad-Byte`)**, scaling cleanly to **9 languages across 6 disjoint scripts** (`EN, DE, FR, LA, GRC, AR, SA, BO, ZH`) paired with natively 100+-language `EmbeddingGemma 2` retrieval and zero-tokenizer continual expansion.
4. **Staged Value Delivery:** Every phase ends with a concrete, testable milestone. Even partial completion produces a standalone, useful, publishable artifact (a modern compact PyTorch trainer at Gate 1; a working local-research agent at Gate 2; empirical minimal-architecture research at Gate 3).
5. **Measure Before Scaling:** Build the automated evaluation harness and hardware micro-benchmark *before* launching multi-day runs. Use a Warmup–Stable–Decay (WSD) learning-rate schedule so runs are checkpointable, branchable, and never wasted.

---

## 2. Hardware Envelope & Compute Reality Check

Target hardware constraint: **1× NVIDIA RTX 4070 Ti (12 GB VRAM, Ada Lovelace SM 8.9, BF16/FP8 Tensor Cores), 128 GB RAM, 20-thread desktop CPU.**

### Estimated Training Budget (BF16 + `torch.compile` + Flash SDPA, ~35–45% MFU ≈ 55–70 TFLOPS effective)

| Model Tier | Active Params | Est. VRAM (Weights + Opt + Acts, ctx 2048) | Est. Throughput | Time / 1B Tokens | Practical Budget |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Smoke** | ~12M | ~2–3 GB | ~220k–300k tok/s | ~1 hr | 100M–300M tok (15–30 min) |
| **Essentialized / Proto** | ~45M | ~4–6 GB | ~110k–150k tok/s | ~2–2.5 hrs | 1.5B–3B tok (3–7 hrs) |
| **Gate 1–2 Reference** | **~125M** | **~7–10 GB** (grad accum, micro-batch 8–16) | **~55k–80k tok/s** | **~3.5–5 hrs** | **5B–8B tok (~20–36 hrs)** |
| **Upper Bound** | ~180M | ~9–11.5 GB (with activation ckpt) | ~35k–50k tok/s | ~6–8 hrs | 5B–8B tok (~35–60 hrs) |

**Key takeaway:**
- **~125M parameters trained on 5B–8B high-signal tokens** is the sweet spot for Gate 1 & Gate 2: comfortably fits in 12 GB VRAM, finishes across 2–3 overnight/weekend sessions, and sits in the proven capability regime (comparable in scale to GPT-2 124M / SmolLM-135M, with modern architecture and far higher data quality).
- **128 GB system RAM** accelerates CPU-side deduplication, tokenization, shard shuffling, synthetic trajectory generation, and local hybrid search indexing without bottlenecking the GPU.

---

## 3. Repository Structure & Configuration Hygiene

```text
coregrad/
├── configs/
│   ├── sources.example.yaml     # Public schema pointing to HF repos & env-configured cache root
│   ├── sources.local.yaml       # GITIGNORED: local dataset cache/backup root (and future optional private sources)
│   ├── model_*.yaml             # Architecture presets (12m, 45m, 125m, looped_30m, ...)
│   └── train_*.yaml             # Schedules, mixtures, hyperparameters
├── data/                        # GITIGNORED: tokenized shards, eval caches, local RAG index
├── runs/                        # GITIGNORED: checkpoints, logs, metrics
├── src/pyrenoia/
│   ├── data/                    # HF/local loaders, cleaners, dedup, shard packer, mixture sampler
│   ├── synthetic/               # Deterministic generators (calc, multi-hop retrieval, abstention)
│   ├── tokenizer/               # Open BPE trainer & special-token registry
│   ├── model/                   # Clean PyTorch Transformer (+ looped/essentialized variants)
│   ├── train/                   # Pretrain (WSD + AdamW/Muon), mid-train, SFT, GRPO/RLVR
│   ├── eval/                    # BPB, language probes, tool-use & RAG faithfulness suite
│   ├── tools/                   # Sandboxed calc, search, read, list_docs, protocol parser
│   └── app/                     # Local Markdown research CLI & document indexer
├── scripts/                     # GPU benchmark, dataset sync, leak-check, training entrypoints
└── tests/                       # Unit tests for model shapes, masking, tool parser, hygiene guard
```

### Repository Hygiene Rules (Enforced from Day 1)
- **Zero Local Paths in Git:** All dataset cache and output roots are configured via environment variables (`COREGRAD_DATA_CACHE`, `COREGRAD_WORK_DIR`) or gitignored `configs/sources.local.yaml`.
- **Reproducible Dataset Manifest:** Every public dataset used is pinned in a public manifest (`configs/datasets.yaml`) by HuggingFace repo ID, revision/commit hash, license, and file list so anyone can reproduce the exact corpus.
- **Automated Hygiene Check:** `scripts/check_hygiene.py` verifies staged files contain no machine-specific paths or large binary artifacts (`.bin`, `.parquet`, `.pt`).

---

## 4. Phased Execution Plan & Go/No-Go Gates

### Phase 0: Environment, Hygiene & Hardware Baseline (Days 1–2)
**Objective:** Establish a clean, reproducible project skeleton and verify real hardware throughput before writing training pipelines.

- [x] Initialize Python project with `uv` (`pyproject.toml`, Python 3.14, PyTorch CUDA 13.4, `tokenizers`, `pyarrow`, `huggingface-hub`, `pytest`, `pyyaml`).
- [x] Set up `.gitignore`, `configs/datasets.yaml`, `configs/sources.example.yaml`, and `scripts/check_hygiene.py`.
- [x] Write a standalone GPU micro-benchmark (`scripts/bench_gpu.py`) testing a 125M transformer with `torch.compile`, BF16, and Flash SDPA at context lengths 1024 and 2048 to measure actual tok/s and peak VRAM on the 4070 Ti.
- [x] **Exit check:** Reproducible environment, verified **52.6k tok/s** at 125M (`seq=2048, mb=4, ckpt=False`, **6.94 GB** peak VRAM, **5.29 h / 1B tok**) and **131.3k tok/s** at 45M (`seq=2048, mb=8`, **6.00 GB** peak VRAM, **2.12 h / 1B tok**); hygiene checks and unit tests passing.

---

### Phase 1: Public Dataset Pipeline, Tokenizer & Eval Harness (Week 1)
**Objective:** Build a 100% public, English-focused, high-signal token pipeline (~6B–8B tokens) and a locked evaluation harness.

#### 1A. Public Pretraining Mixture (~6B–8B Tokens Packed into `uint16` Shards)
Prioritize **reasoning density, clean modern prose, and structured syntax** over raw encyclopedic trivia:

| Category | Target Share | Public Open Sources | License | Rationale |
| :--- | :---: | :--- | :--- | :--- |
| **Educational Web Prose** | ~45% | `HuggingFaceFW/fineweb-edu` (`sample/10BT` shards) | ODC-By | Clean, coherent, modern informative English |
| **Pedagogical Textbooks & Stories** | ~25% | `HuggingFaceTB/cosmopedia` (OpenStax, Khan Academy, Stanford, stories) | Apache-2.0 | Dense step-by-step explanations & long-form discourse |
| **Code & Structured Syntax** | ~15% | `bigcode/starcoderdata` (Python, JSON, YAML, Shell, JS/TS, Rust, C/C++) / `codeparrot/github-code-clean` | Permissive | Algorithmic logic, strict syntax, schema discipline |
| **Math & Formal Reasoning** | ~12% | `HuggingFaceTB/finemath` | ODC-By | Multi-step logical chains & symbolic manipulation |
| **Synthetic Bootstrap** | ~3% | Early format/QA/arithmetic mix | Open (generated) | Smooth bridge into Gate 2 mid-training |

*Additional public downloads (only if needed, cached to the configured HuggingFace backup root):*
- 1–2 extra shards of `HuggingFaceFW/fineweb-edu` (`sample/10BT`) if we want >3B tokens of pure educational English prose.
- A clean public instruction/chat SFT dataset (e.g., `HuggingFaceTB/smol-smoltalk`, Apache-2.0) for Phase 3 general conversational polish alongside tool use.
- *Encyclopedic dumps (e.g., Wikipedia):* Deliberately excluded from Gate 1 pretraining; reserved both as an optional public **external retrieval corpus** for Gate 2 demos and as the control condition in Gate 3's cognitive-core purity experiment.

#### 1B. Data Processing Pipeline & Tokenizer
- Streaming cleaners per source (Parquet/JSONL): Unicode normalization, whitespace cleanup, length/quality filters, strict document-level train/val split.
- Fast CPU-side deduplication (exact SHA-256 + MinHash LSH near-dedup) leveraging 128 GB RAM.
- Train a **16,384-token byte-level BPE tokenizer** (100% public data) with dedicated reserved special tokens:
  `<|bos|>`, `<|eos|>`, `<|pad|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|think|>`, `<|/think|>`, `<|call|>`, `<|/call|>`, `<|result|>`, `<|/result|>`, `<|cite|>`, `<|/cite|>`.
  *(Why 16,384? At `d_model=768`, 16k vocab saves ~26M embedding parameters vs. 50k — critical for Gate 3 essentialization — while maintaining strong English + Python + JSON fertility. Benchmark 16k vs. 32k fertility on a sample before locking.)*
- Pack documents with `<|eos|>` boundaries into memory-mapped binary shards (`train/*.bin`, `val/*.bin`) with a deterministic domain-weighted sampler.

#### 1C. Automated Evaluation Harness (Built Before Training)
- **Language Quality (Gate 1):**
  - Tokenizer-agnostic **Bits-Per-Byte (BPB)** on fixed held-out validation splits (Edu-Web, Textbooks, Code, Math).
  - Lightweight zero-shot probes: HellaSwag (subset), ARC-Easy, LAMBADA, BLiMP (grammar).
  - Fixed 20-prompt qualitative suite logged at every checkpoint.
  - Calibration run against an open reference model (e.g., `HuggingFaceTB/SmolLM2-360M` and/or `SmolLM2-135M`) to ground target scores.
- **Cognitive Core Suite (Gate 2 — scaffolded now, scored in Phase 3):**
  - Tool-call syntax validity & argument schema pass rate.
  - Tool-routing accuracy (call tool vs. answer directly vs. abstain).
  - 1-hop & 2-hop synthetic retrieval QA with mandatory citations.
  - 1-to-3-step calculator/reasoning accuracy.
  - Public Markdown library QA benchmark (built from held-out OpenStax/Wikipedia articles converted to Markdown).

- [x] **Exit check:** Tokenized train/val shards built (**6.70B unique train tokens + 16.48M val tokens** across `edu-en`, `cosmo`, `code-starcoder`, `finemath`), 16,384-vocab public BPE tokenizer locked (>4.0 B/tok English), eval harness and live training monitor verified end-to-end (9/9 tests & hygiene passing).

---

### Phase 2: Gate 1 — Coherent Minimal Language Model (Weeks 2–3)
**Objective:** Train a clean, modern ~125M English language model from scratch that generates coherent, grammatical, on-topic prose.

#### 2A. Reference Architecture (`coregrad-125m`)
Modern dense decoder-only transformer in ~300–400 lines of readable PyTorch:
- **Geometry:** `n_layer=16`, `d_model=768`, `n_heads=12`, `n_kv_heads=4` (GQA 3:1), `d_ff=2048` (SwiGLU), `vocab_size=16384`, `max_seq_len=2048`, tied input/output embeddings → **~124M parameters** (deep-and-narrow ratio favors reasoning over memorization at small scale).
- **Stabilizers & Speed:** Pre-RMSNorm, **QK-Norm**, RoPE (`theta=10000`), bias-free linear layers, Flash SDPA, `torch.compile`.
- **Optimization:**
  - Start with fused **AdamW** baseline; test **Muon** on 2D hidden matrices during the 45M prototype run (consistently 20–35% faster convergence in compact LLM benchmarks).
  - **WSD (Warmup–Stable–Decay) LR schedule:** warmup 2% → constant peak LR → checkpoint every 500M tokens → branch short 10% decay runs to evaluate or anneal without restarting.
  - Effective batch size: **262,144 tokens/step** (e.g., micro-batch 8 × seq_len 2048 × grad_accum 16).

#### 2B. Progressive De-Risking Ladder
1. **Run 0 — Smoke (`coregrad-12m`, 150M tokens, ~20 min):** Verify gradient flow, loss smoothness, checkpoint save/resume, eval logging, zero NaNs.
2. **Run 1 — Fast Prototype (`coregrad-45m`, 1.5B tokens, ~4 hrs):** Validate data mixture balance, LR/WD, and AdamW vs. Muon before committing >24 hours.
3. **Run 2 — Gate 1 Base (`coregrad-125m`, 5B–8B tokens, ~24–36 hrs across resumable sessions):** Stable pretraining + 500M-token high-quality annealing decay (upsampling Cosmopedia textbooks + FineMath + clean Python/JSON + top-scoring FineWeb-Edu).

#### Gate 1 Pass Criteria
- [x] Smooth, converged validation BPB across all 4 domains (`coregrad_125m_base`, 6.0B tokens, Muon + WSD: **mean BPB `0.7371`** — `cosmo=0.5430` ppl 6.03, `code-starcoder=0.5610` ppl 3.13, `finemath=0.8539` ppl 6.78, `edu-en=0.9904` ppl 17.08).
- [x] Matches or beats GPT-2 124M quality on clean English validation BPB and grammar/completion probes (**93.8% (30/32)** grammar minimal pairs; **62.5% (15/24)** 4-way completions including **100% science**, **66.7% logic**, **66.7% commonsense**).
- [x] Qualitative 20-prompt review: coherent, grammatical, on-topic English, valid JSON/Python blocks, and clear confirmation that offloading exact arithmetic (`calc`) and exact facts (`search`/`read`) is the right Gate 2 target.

---

### Phase 3: Gate 2 — Cognitive Core: Tool-Use, Reasoning & Local Research (Weeks 4–6)
**Objective:** Transform the Gate 1 base model into a 100% open cognitive core that thinks, invokes a compact tool set, reasons over retrieved Markdown documents, and abstains honestly when evidence is absent.

#### 3A. Minimal Canonical Tool Protocol
A compact, unambiguous 4-tool interface designed for high reliability at ~125M parameters:

```text
<|user|>What year did Author X publish Book Y, and how many years before Z?<|/user|>
<|assistant|><|think|>I should look up the publication years of Book Y and Z in the document index, then calculate the difference.<|/think|>
<|call|>search(query="Author X Book Y publication year", k=3)<|/call|>
<|result|>[{"doc_id": "d412", "span": [1200, 1650], "text": "...Book Y was first published in 1962..."}]<|/result|>
<|call|>search(query="Z publication year", k=3)<|/call|>
<|result|>[{"doc_id": "d889", "span": [400, 820], "text": "...Z appeared in 1979..."}]<|/result|>
<|call|>calc(expr="1979 - 1962")<|/call|>
<|result|>17<|/result|>
<|think|>Book Y was published in 1962 (d412) and Z in 1979 (d889). The difference is 17 years.<|/think|>
Author X published Book Y in 1962 <|cite|>d412<|/cite|>, which was 17 years before Z appeared in 1979 <|cite|>d889<|/cite|>.<|eos|>
```

**Core Tool Set (4 Primitives):**
1. `search(query, k=3)` — **Hybrid Retriever (EmbeddingGemma 2 + BM25 via RRF):**
   - Uses `google/embeddinggemma-2` (Apache-2.0, selective text-only backbone ~270M params / ~550 MB BF16, MRL 256d/768d) for semantic/conceptual retrieval combined with SQLite FTS5 BM25 for exact entities, dates, and identifiers, fused via Reciprocal Rank Fusion (RRF).
   - Returns **compact ~200–300 token passages (`k=3`)** sized to fit cleanly inside a 2048-token context window (trimming larger external chunks around the peak similarity span when bridging to external indexes).
   - Decoupled behind a clean `Retriever` interface so high-throughput synthetic training/GRPO rollouts can use instantaneous BM25 while live research & public benchmarks use full hybrid EmbeddingGemma 2 + BM25 (and external vector indexes can be plugged in via a thin adapter).
2. `read(doc_id, start, length)` — expand surrounding context around a retrieved chunk.
3. `calc(expr)` — safe AST-evaluated arithmetic/Python expression runner.
4. `list_docs(filter)` — browse available document titles/metadata in the mounted library.

#### 3B. 100% Public + Deterministic Synthetic Post-Training Data
1. **Normalized Public Tool-Calling Corpora:** Convert `NousResearch/hermes-function-calling-v1` (Apache-2.0), `Salesforce/xlam-function-calling-60k` (CC-BY-4.0), and `glaiveai/glaive-function-calling-v2` into the canonical `<|call|>` / `<|result|>` format. Filter to clean 1–4 argument calls and preserve "no tool required" turns.
2. **Clean Public General Chat SFT:** Optional slice of `HuggingFaceTB/smol-smoltalk` (Apache-2.0) for natural instruction following and concise answers when no tool is needed.
3. **Deterministic Python Synthetic Generators (`src/pyrenoia/synthetic/` — fully open & reproducible):**
   - **Calculator & Multi-Step Reasoning (~100k trajectories):** Arithmetic, unit conversions, percentages, date differences, and 2–3 step chained word problems offloaded to `calc(...)`.
   - **Fictional-World Multi-Hop Retrieval (~100k trajectories):** Procedurally generated mini-libraries with *fictional* entities/dates/facts (impossible to memorize!), paired with 1-hop and 2-hop questions requiring `search` → `read` → grounded `<|cite|>` synthesis.
   - **Negative, Retry & Abstention (~40k trajectories):** Queries where the first search returns noisy hits (teaching query reformulation) or where the document store genuinely lacks the answer (teaching calibrated abstention instead of hallucination).
   - **Public Open-Textbook Grounded QA (~30k trajectories):** Passage-grounded QA & summarization traces built from public OpenStax / Wikipedia Markdown articles (with a strictly held-out subset reserved for evaluation).

#### 3C. Three-Stage Training Recipe
1. **Stage 2A — Cognitive Mid-Training & Context Extension (Annealing from Gate 1 stable checkpoint, ~1.5B tokens, ~6–8 hrs):**
   - Extend working context **`2048 → 4096`** via RoPE base scaling (`theta: 10000 → 100000`) with activation checkpointing (~4.3–5.5 GB VRAM on 4070 Ti) to double room for multi-passage tool outputs.
   - Mix 50% clean pretraining replay (prevents forgetting) + 25% synthetic reasoning/retrieval/calc trajectories + 15% normalized public tool/instruction traces + 10% code/math; decay LR cleanly.
2. **Stage 2B — Supervised Fine-Tuning (SFT, ~50M–150M tokens, ~1–2 hrs):**
   - Loss computed **only** on assistant tokens (`<|think|>`, `<|call|>`, final response); `<|user|>` and `<|result|>` tokens masked.
3. **Stage 2C — Verifiable RL Polish (GRPO / RLVR, ~2–6 hrs, high-leverage stretch):**
   - Online rollouts on deterministic synthetic environments (calculator + fictional multi-hop retrieval + abstention).
   - Purely programmatic rewards: `+0.2` valid tool syntax & execution, `+0.5` exact answer match, `+0.2` grounded citation matching retrieved `doc_id`, `-0.5` hallucinated citation or fabricated tool output.

#### 3D. Local Markdown Research CLI (`src/pyrenoia/app/`)
- Standalone **EmbeddingGemma 2 (text-only, MRL) + SQLite FTS5 BM25** indexer for **any user-specified folder of Markdown files**, with compact ~250-token chunking (or peak-relevance excerpt extraction for externally indexed longer chunks).
- Tested publicly on a reproducible open Markdown demo library (e.g., OpenStax chapters / public Wikipedia articles).
- Works immediately on any personal library of Markdown books and notes at runtime — **without ever training on private data**.
- Exposes a clean retriever/backend interface so external vector-DB indexes or research-agent harnesses can integrate via a thin adapter (or an OpenAI-compatible/subprocess agent endpoint).

#### Gate 2 Pass Criteria
- [x] **Tool Syntax:** ≥ 95% valid, parseable tool calls on held-out test prompts (**100.0% (377/377)** on Gate 2 suite; **100.0% (186/186)** on held-out GSM8K).
- [x] **Routing & Abstention:** ≥ 85% accuracy deciding when to call a tool vs. answer directly vs. abstain when evidence is absent (**100.0% (30/30)** Gate 2 abstention; **2/2** clean OOD no-tool chat routing after SFT v2 system-prompt alignment; 16% on adversarial SQuAD v2 traps — target for GRPO).
- [x] **Offloaded Reasoning:** ≥ 75% exact accuracy on held-out 1-to-3-step `calc` reasoning problems (**100.0% (100/100)** on locked Gate 2 calc suite; vs. 0% with tools disabled).
- [x] **Grounded Retrieval:** ≥ 70% factually accurate, properly cited answers on held-out 1-hop & 2-hop synthetic retrieval tasks (**94.4% (85/90)** accuracy, **96.7%** citation rate, **0** hallucinated citations vs. 0% without tools; plus **80.0%** target-doc citation / **28.0%** exact span match on 100 unseen SQuAD v2 Wikipedia tasks).
- [x] **End-to-End CLI Demo:** Verified live co-resident `coregrad-125m` + `google/embeddinggemma-2` (256d MRL) + SQLite FTS5 BM25 (RRF) over a 35-article / 250-chunk public Markdown library (`scripts/build_public_demo_library.py` + `scripts/research_cli.py`): **8/8 (100%) grounded citations**, **0** hallucinated citations, **2.21 GB** total co-resident VRAM; full user guide published in `docs/LOCAL_RESEARCH_GUIDE.md`.

---

### Phase 3.5: Core Study Template, Provenance & Study Guide (`docs/`)
**Objective:** Turn `coregrad` into a self-contained, fully cited open study template so anyone with a single consumer GPU can understand, replicate, and extend Gates 1–2.

- [x] `docs/DATASETS.md` — Complete dataset & reference-model registry (repo IDs, pinned revisions, licenses, citations, pretraining/SFT mixtures, exact token & dedup counts).
- [x] `docs/REFERENCES.md` — Full structured bibliography of prior research used across architecture, optimization, tokenization, data curation, tool-use, verifiable RL, retrieval, and Phase 4 directions.
- [x] `docs/STUDY_GUIDE.md` — Chapter-by-chapter technical study guide mapped directly to `src/pyrenoia/`, grounded in our measured ablations (16k vs. 32k fertility, Muon vs. AdamW, `12M → 45M → 125M` scaling, SFT sequence packing, Gate 2 tools ON vs. OFF & OOD SQuAD v2 / GSM8K findings), with *"Further Study"* pointers and suggested reader exercises.

---

### Phase 4: Gate 3 — Essentializing the Cognitive Core (Weeks 7–10+)
**Objective:** Systematically strip down parameter count, architecture, and training budget on the locked Gate 1 + Gate 2 suite to map the **minimum viable cognitive core** Pareto frontier.

1. **Parameter Compression Ladder:** Dense cores at **125M → 60M → 30M → 15M → 8M** to locate the exact capability cliffs for tool syntax, routing, and grounded synthesis.
2. **Looped / Recursive Cognitive Cores:** Weight-shared depth (e.g., **4–6 unique layers looped 3–4×** with lightweight per-step norms/embeddings) — decoupling reasoning depth from parameter count, tested head-to-head against iso-parameter dense baselines on 2-hop retrieval and multi-step `calc`.
3. **Tokenizer & Embedding Minimization:** Compare 16k vs. 8k vs. 4k BPE and factorized embeddings (`d_embed < d_model`) where embeddings dominate tiny parameter budgets.
4. **Distillation & Data-Efficiency Ablations:** Distill logits/trajectories from the Gate 2 125M core into 15M–30M students; measure minimum token budgets needed to cross Gate 2 thresholds.
5. **Cognitive Core Purity Experiment:** Controlled A/B test at 30M–45M scale comparing pretraining *with* vs. *without* encyclopedic Wikipedia text — directly testing whether stripping world-fact memorization improves externalized tool-use and reasoning accuracy per parameter.

#### Gate 3 Pass Criteria — **PASSED**
- [x] Reproducible Pareto table comparing **6 core variants** against the 125M reference (`125m`, `45m-dense`, `45m-looped14`, `25m-dense`, `25m-looped12`, `25m-looped14`) across Gate 1 BPB, locked Gate 2, locked OOD (SQuAD v2 + GSM8K + chat), and procedural multi-step syllogism depth (`D = 2..12`) in [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md).
- [x] At least one **≤ 35M parameter** model achieving ≥ 85% of the Gate 2 125M reference score on tool-use & grounded retrieval (all three ~25–26M cores pass: `100%` syntax, `98–99%` calc, `86.7–88.9%` retrieval [91–94% of `125m`], `0` hallucinated citations, `100%` abstention; `45m-looped14` hits `0.8402` base BPB, `97.8%` retrieval, and **`28.0%` OOD SQuAD EM — beating `125m`**).
- [x] Documented empirical findings on looped vs. dense depth (`1+4×3+1` prelude-recurrent-coda beats both iso-parameter dense and `6×2` looping on BPB, SFT loss, OOD reading, and OOD latent logic depth).

---

### Phase 4B (Research Track): Latent Memory Bridge (Middle-Layer Knowledge Injection) — **COMPLETED**
**Objective:** Go beyond text-only tool outputs by testing whether a 125M model can directly query and read an external knowledge base in latent space under a strict falsifiable causal control (`OFF` vs. `SHUFFLED` vs. `MATCHED`).

- [x] **Mechanism 1 — Learned Latent Query Head (`src/pyrenoia/model/memory_bridge.py`, `scripts/run_phase4b_query_head.py`):** Layer sweep (layers 3–18) on frozen `coregrad_125m_base` showed monotonic semantic emergence peaking at **Layer 18/18: `79.8% R@5` (82.8% of `EmbeddingGemma 2`), `88.8% R@10` with 0 generated search tokens** (18.8s training).
- [x] **Mechanism 2 — Retrofitted Zero-Init Gated Cross-Attention (`scripts/run_phase4b_bridge.py`):** Tested 5 variants (`1-vec EmbeddingGemma 2`, `8-slot RETRO`, `160-tok unpooled RETRO`, plus upper-layer co-adaptation 9–17 with 20% memory dropout). **Falsified by `SHUFFLED` control (`Δ_causal ≈ 0.000` across all 5 runs):** `OFF → MATCHED` (`1.832 → 1.228 BPB`) was 100% content-blind QA-format adaptation because randomly initialized cross-attention lacks pretrained induction/copy circuits at small (~100k answer-token) budgets.
- [x] **Mechanism 3 — Independent Precomputed GQA KV-Bank Injection (`encode_kv_passage` / `forward_with_kv_bank`, `scripts/run_phase4b_kv_memory.py`):** Precomputes per-passage pre-RoPE GQA `(K, V)` tensors offline (`2.93 MB/passage` in bf16; `3.5s` for 406 passages) and injects them directly into `coregrad-125m`'s pretrained self-attention induction heads (**zero training, zero query-time passage prefill**). Achieved massive causal transfer on held-out SQuAD v2 (`sft_v2`: `k=1` **`Δ = −0.875 BPB` / `20.0% EM` (12×)**; `k=4` **`Δ = −0.784 BPB` / `12.5% EM` / `9.6% F1`** — 88% of full joint text-in-prompt EM and higher F1; `k=8` **`Δ = −0.523 BPB`**). Wired as opt-in `--kv-cache` / `--query-head` into `scripts/research_cli.py` and `src/pyrenoia/app/cli.py`.
- [x] **Published full tables & analysis in [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md).**

---

### Phase 4C (Architecture & Optimizer Breakthrough): Curing Loop Attractors + Outer GRU Depth-RNN — **COMPLETED**
**Objective:** Diagnose single-token repetition observed in early looped checkpoints, stabilize optimization with live health telemetry, and design an improved recurrent core architecture.

- [x] **Root-Cause Fix (`src/pyrenoia/train/optim.py`, `src/pyrenoia/model/transformer.py`):** Identified and fixed two coupled bugs: (1) Muon aspect-ratio scaling (`0.2 * sqrt(max(m,n))` + weak `0.2×` WD) inflated weights to `wRMS ≈ 0.65` and residuals to `actRMS ≈ 2,700` while hiding behind Pre-RMSNorm `1/||W||` gradient shrinkage; (2) adding `~1.3`-norm `loop_emb` to a `25,000`-norm residual rounded `loop_emb` to exact zero in BF16. Fixed via Keller Jordan `sqrt(max(1, m/n))` scaling + full `weight_decay`, scale-safe `loop_mode: rms_add`, and an **Outer Gated Depth-RNN + Prelude Re-Injection (`loop_mode: gru`)**.
- [x] **4-Vital Early Warning Monitor (`trainer.py`, `monitor.py`):** Added live tracking and dashboard plots for `max_w_rms`, `max_layer_gn`, `act_rms`, `max_logit`, `rep4_t0`, `rep4_t07`, `loop_cos`, and `loop_gate_mean`.
- [x] **Controlled 4-Way 300M-Token Diagnostic (`seed=1337`, fixed Muon):**
  - `25m-dense` (`25.2M`, 12d): BPB `1.0093`, `T=0.7` rep4 `36.5%`.
  - `25m-looped14` (`26.1M`, `1+4×3+1`, `rms_add`): BPB `0.9904` (`−0.0189`), `T=0.7` rep4 `22.4%`, zero stutter.
  - `25m-looped14-gru` (`27.1M`, `1+4×3+1`, `gru`): BPB `0.9726` (`−0.0367`), `loop_cos` `0.881`, markedly better prose expressivity.
  - **`coregrad-32m-looped16-gru` (`33.04M`, Huginn-style `2+4×3+2`, `gru`) — New Standard Core:** BPB **`0.9634` (`−0.0459` vs dense)**, `wRMS 0.078`, `actRMS 6.6`, `T=0.7` rep4 **`18.0%` (½ of dense)**, `94.7k tok/s`, `7.57 GB` VRAM.
- [x] **3-Point 100M-Token Muon Bracket Check on `32m-looped16-gru`:** `gentle` (`muon_lr=0.015, wd=0.03`) beat both baseline (`0.020 / 0.10`, `−0.0259` BPB at Step 600) and `hot` (`0.035 / 0.05`, `−0.0059` BPB at 100M with `3.6×` lower `actRMS`). Derived exact Ornstein-Uhlenbeck stationary law `wRMS_eq ≈ 0.190 * sqrt(muon_lr / wd)`, locking **`muon_lr=0.015, wd=0.05`** (`wRMS_eq ≈ 0.104`) for Phase 5.2's `1.5B`-token run.

---

### Phase 4.5: Research Findings & Essentialization Addendum (`docs/EXPERIMENTS.md`) — **COMPLETED**
**Objective:** Publish the complete Gate 3, Latent Memory Bridge, and Loop-Attractor/Outer-GRU empirical findings so the repository stands as an open mini-monograph.

- [x] `docs/EXPERIMENTS.md` (Section 1: Phase 4B Latent Memory Bridge; Section 2.1–2.2: 6-Model Gate 3 Pareto Frontier & Logic Depth Probe; Section 2.3: Loop-Attractor Root Cause & 4-Way Outer GRU Ablation — plus ongoing Phase 5 results).

---

### Phase 5 (Active): `coregrad-DSL`, Compact Reasoning, Interleaved Mid-Training & Scale-Up

#### Phase 5.1 — Unified `coregrad-DSL` Runtime & BPE-Aligned Reasoning (`COMPLETED`)
Replace verbose error-prone English scratchpads and separate calculator/symbolic/Python tools with one terse, deterministic ASCII-functional DSL wired transparently behind `calc(expr)` (preserving the 4-tool interface):
- [x] **Sandboxed `coregrad-DSL` Runtime (`src/pyrenoia/tools/dsl.py`, `tests/test_dsl.py` — `34/34` tests):** Custom recursive-descent parser + fuel/depth/list-bounded evaluator supporting arithmetic, `let` bindings, short-circuit `if(cond, a, b)`, `1..n` ranges, `|>` pipelines (`map`/`filter`/`fold`/`sum`/`len`/`sort`), bounded recursive functions, **SymPy** symbolic ops (`solve`, `diff`, `int`, `simplify`, `expand`, `factor`, `subs`, `limit`), and an exact forward-chaining Horn/exclusion logic prover (`prove(...)`).
- [x] **4-Level Open-Vocab BPE-Aligned DSL Curriculum (`src/pyrenoia/synthetic/dsl_gen.py`):** Generates verifiable trajectories pairing natural English problems with left-to-right, space-aligned `calc(...)` DSL invocations across `logic`, `bindings`, `pipelines`, and `symbolic` levels.
- [x] **GPU Verification (`scripts/run_logic_depth_probe.py`, `docs/EXPERIMENTS.md` §3):** Falsified upfront-`bind:` lookahead `lot` (`20–40%` OOD) and 32-word generator memorization, then proved that **open-vocab + BPE-aligned operator spacing (`a -> b`)** preserves exact BPE token-ID identity with English prose (using *fewer* tokens!) — lifting `coregrad-DSL` `prove(...)` to **`78.3% ID / 44.4% OOD`** on `25m-looped14` and **`76.7% ID / 50.0% OOD`** (`d2=87.5%`, `d10=60.0%`, `99.2%` valid tool syntax) on `45m-looped14` (`+34–40%` ID and `+15%` OOD over English `cot`).

#### Phase 5.2 — Interleaved Pre/Post WSD Mid-Training A/B & `3.5B` Scale-Up on `coregrad-32m-looped16-gru` (`COMPLETED`)
Tested whether mixing assistant-masked tool/`coregrad-DSL`/reasoning trajectories directly into the WSD annealing decay phase outperforms traditional sequential pretraining → SFT on our `33.04M` `2+4×3+2` Outer GRU core (`muon_lr=0.015, wd=0.05`):
- [x] Built unified Phase 5 training data (`scripts/prepare_phase5_data.py`: `193,250` train / `2,600` val trajectories + locked 160-task `dsl_eval_tasks.json` & `scripts/eval_dsl.py`) and added packed assistant-masked interleaved decay + optimizer-state branching to `trainer.py` (`35/35` unit tests).
- [x] Pretrained `coregrad-32m-looped16-gru` to a reusable **`1.2B`-token WSD plateau** (`mean_bpb=0.9374` best, `wRMS=0.120`, `actRMS=13.1`, `94.8k tok/s`).
- [x] Ran controlled **`300M`-token A/B decays** (`1.5B` total) — **Decisive win for Interleaved WSD (Branch B / B+):**
  - **Branch A (`p5a_sft`, sequential):** `0.8471` base BPB → degraded to `1.0169` after 2-epoch SFT (`+0.170` forgetting), `98.9%` Gate 2 retrieval, `96.2%` `coregrad-DSL` (`85%` logic), `32%` SQuAD EM, `48%` unans. abstention.
  - **Branch B (`p5b_interleaved`, 0 extra SFT!):** Retained **`0.8903` BPB** (`−0.1266` less forgetting!), **perfect `100/100/100/100(0h)/100` Gate 2**, **`97.5%` `coregrad-DSL`** (`90%` unseen-vocab `prove()`), `30%` SQuAD EM, `8%` GSM8K. Light 7.5-min polish (`p5b_polish`) lowered SFT val loss to `0.8424`, lifted SQuAD cite to `58%` / `38%` unans. abstention / `50%` 4-way completion.
- [x] **Resumed winning recipe to `3.5B` tokens (`3.0B` plateau + `500M` interleaved decay + 600-step polish):** Post-trained BPB improved to **`0.8622` (`0.8706` polished)**, SFT val loss **`0.8232`**, grammar **`90.6%`** (`96.9%` plateau), `actRMS=5.6`, greedy rep4 **`40.3%`**, **perfect `100%` Gate 2**, **`98.8%` (`158/160`) `coregrad-DSL` (`95.0%` unseen-vocab `prove()`, `100%` bindings/pipelines/SymPy)**, and `10.0%` GSM8K (`3.5b_interleaved`). Full tables in [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md) §4.

#### Phase 5.3 — `coregrad-Byte` (H-Net UTF-8 Dynamic Patching) & User-Centric Multi-Script Core (`ACTIVE`)
With `coregrad-32m-looped16-gru` validated as a `100%` Gate 2 / `98.8%` `coregrad-DSL` cognitive core at `~25M` non-embedding parameters, Phase 5.3 replaced fixed BPE tokenization with self-learned UTF-8 H-Net dynamic patching (`coregrad-Byte`), proved empirical multi-script capacity scaling, trained our flagship `75M` 9-language / 6-script cognitive core (`v1.0`), and now transitions to user-centric documentation, interactive multilingual research tooling, and guided private-corpus adaptation:

- **Phase 5.3A — Gate 4: `coregrad-Byte` (H-Net Self-Learned UTF-8 Patching + `2+4×3+2` Outer GRU) vs. `16k` BPE (`PASSED!`):**
  - Replace the `16k` BPE table (`8.4M` params) with raw **UTF-8 bytes (`0..255`) + `32` special protocol slots = `288` vocab (`0.15M` emb params)**:
    - `2` local causal sliding-window byte encoder layers (`flex_attention`, `W=256`) → **H-Net cosine-similarity Boundary Router** (`LayerNorm` + ratio loss, `R ≈ 4.5×` bytes/chunk) → **`4×3` Shared Outer-GRU Global Core** → **Parallel $O(\log M)$ EMA Smoothing + STE Upsampler** → `2` local causal sliding-window byte decoder layers → `288`-way head.
  - [x] **Controlled Parity Test 1 (Language Modeling — `PASSED`):** Trained `coregrad-32m-hnet-gru` (`25.59M` total / `25.44M` non-emb — 23% smaller than `33.04M` BPE!) on `1.20 GB` raw UTF-8 (`146 min`, `134.3k B/s`, `8.56 GB` VRAM). On an exact same-raw-text audit (`319 KB` held-out text), `coregrad-Byte` landed within **`+0.0181` BPB** of `16k` BPE (`1.0539` vs `1.0358`), **beat `16k` BPE outright on `code-starcoder` (`−0.0318` BPB)**, jumped to **`50.0%` 4-way completions** (vs `37.5%`), halved repetition (`8%/37%` vs `18%/76%`), emitted 100% valid UTF-8 from step 300+, and self-discovered crisp English/Python/DSL (`|<=|`, `|->|`) boundaries ([`EXPERIMENTS.md`](../docs/EXPERIMENTS.md) §5).
  - [x] **Controlled Parity Test 2 (Gate 2 & `coregrad-DSL` SFT — `PASSED`):** From only `1.20 GB` (`300M` BPE-eq) pretraining, `gate4_32m_hnet_sft` hit **`100.0%` tool syntax (`373/373`)**, **`100.0%` calc**, **`91.1%` grounded retrieval (`96.7%` cite, `0` halluc. — beating `1.5B` `25m-looped14`!)**, **`100.0%` abstention**, **`100.0%` on DSL bindings, pipelines & SymPy** (`90.0%` overall DSL, `100%` syntax), and `4.0%` GSM8K (`100%` syntax). SQuAD v2 `k=3` passages (`~4.5–5.5 KB`) clipped the `4096 B` window, confirming `8,192 B` context for `PyrenoiaByteLM v2`.
  - [x] **Architecture Optimization A/B (`COMPLETED`, 7 controlled `300 MB` arms, [`EXPERIMENTS.md`](../docs/EXPERIMENTS.md) §5.2):** Locked **uniform width (`d_byte == d_core`, avoiding `d_byte` bottleneck & `core_in/out_proj` overhead)**, **residual-init causal `Conv1d(k=4)` + `chunk_bucket=64`** (`203k B/s`, `5.61 GB` VRAM, exact `R=4.53`, `−0.023 BPB` on code, `+8.4%` 4-way, native 2–4 byte UTF-8 fusion), **`muon_lr=0.015 / peak_lr=8e-4 / wd=0.05`**, **train-only `--compile-blocks`** (`+40–51%` faster, `−2–3 GB` VRAM), and **pretrain at `L=4096, mb=4` → zero-shot/anneal at `L=8192`** (every `4k`-trained arm improved zero-shot at `8k`!).

- **Phase 5.3B — Universal Multi-Script Core (`Stages 0–2 COMPLETED` → `Stage 3 User-Centric Enhancements ACTIVE`):**
  - [x] **Stage 0 (Empirical Capacity Scaling Law — `COMPLETED`, [`EXPERIMENTS.md`](../docs/EXPERIMENTS.md) §5.3):** Ran the full `3 × 3` grid (`14.1M / 25.6M / 54.7M` × `K ∈ {1 (EN), 2 (EN+DE), 4 (EN+RU+AR+ZH)}` at matched `150 MB`/lang UTF-8). Measured **$\gamma_{\text{same}} \approx 0.0\text{–}0.15$** (strong positive transfer `−0.11 to −0.13 BPB` on EN when adding DE) and **$\gamma_{\text{script}} \approx 0.35$** (`25.6M` pinched by `+0.054 BPB` on 4 scripts, while **`54.72M` (`d=768`, `5.28 GB` VRAM)** erased interference completely — `en=1.515 vs 1.512`, `ru=0.998`, `ar=1.139`, `zh=2.095` — and generated 100% valid 4-script UTF-8!).
  - [x] **Stage 1A (Anchor Multi-Script Core — `4.0 GB` WSD Plateau `COMPLETED`, [`EXPERIMENTS.md`](../docs/EXPERIMENTS.md) §5.4):** Trained `coregrad-75m-hnet-v2-conv` (`74.73M` / `74.47M` active non-emb, `d=896`, `6.55 GB` VRAM, `82.2k B/s`) on 100% public `5.01 GB` 12-domain UTF-8 shards (**6 scripts / 9 languages:** `EN, DE, FR, LA, GRC, AR, SA, BO, ZH` + `code`/`finemath`/`cosmo`). Hit `mean_bpb = 1.1414` (`4k`) → **`1.1272` zero-shot at `8k`** (`12/12` domains improved) and **100% valid UTF-8 generation across all 9 languages**.
  - [x] **Multi-Script Routing A/B (`COMPLETED`, 3 × `500 MB` arms, [`EXPERIMENTS.md`](../docs/EXPERIMENTS.md) §5.5):** Compared 1-stage fixed-byte (`1.4140` at `8k`) vs. **Entropy-Adaptive** (`target_bits=4.8`, **`1.4124` at `8k`**, equalized `Bits/Chunk` spread `2.66× → 1.65×`) vs. **2-Stage Hierarchical H-Net** (`1.4254` at `8k`, `−0.116 BPB` on `code`, logged for Phase 6).
  - [x] **Stage 1B (`4.0 → 8.0 GB` Plateau Resume with Speed-Neutral Entropy-Adaptive Routing — `COMPLETED`, [`EXPERIMENTS.md`](../docs/EXPERIMENTS.md) §5.6):** Resumed `coregrad_75m_byte_9lang_p4gb` (`step 7,629 → 15,258`, `876 min`, `84.7k B/s`, `7.24 GB` VRAM) with `--target-bits-per-chunk 5.8`, dropping flat-plateau `mean_bpb` from `1.1414 →` **`1.1125`** (`zh: 2.117 → 2.039`, `−0.077 BPB`). Archived reusable flat-plateau checkpoint `ckpt_8.0GB.pt`.
  - [x] **Stage 2 + Polish (`8,192 B` Cross-Lingual Interleaved Decay & Doc-ID Polish → `coregrad-75m-byte v1.0` `COMPLETED`, [`EXPERIMENTS.md`](../docs/EXPERIMENTS.md) §5.6):** Ran `1.50 GB` 50/50 interleaved decay (`289.5 min`) + a `31.7-min` (`160 MB`, `305`-step, AdamW `1e-4 → 1e-5`, `80%` doc-ID-diversified SFT / `20%` 12-domain replay) polish pass (`9.66 GB` cumulative). **Flagship `v1.0` results (`coregrad_75m_byte_9lang_stage2_polish`):**
    - **12-Domain BPB:** **`1.0375` (`4k`) → `1.0177` (`8k`)** (all 12 domains improved with zero forgetting; record-low greedy `rep4 = 24%`).
    - **Gate 2:** **Perfect `100.0%` across all 5 metrics** (`100%` syntax `372/372`, `100%` calc `100/100`, `100%` retrieval `90/90`, `100%` cite `0` halluc., `100%` abstention `30/30`).
    - **Locked `coregrad-DSL`:** **`95.6%` (`153/160`)** (`100%` bindings, pipelines & SymPy; `82.5%` unseen-vocab `prove()`).
    - **Locked OOD (All-Time Project Records):** **`100%`** chat, **`12.0%` (`6/50`, `100%` syntax)** GSM8K (`3×` `125M`!), **`28.0%`** SQuAD EM, **`52.0%`** SQuAD unanswerable abstention (`3.25×` `125M`!), and **`46.0%` (`halluc = 1`)** SQuAD target-doc citation (jumped from `0.0% / 27h` after doc-ID diversity polish!).

  - **Stage 3 — User-Centric Documentation, Interactive Multilingual Research & Private-Corpus Adaptation (`ACTIVE`):**
    1. [x] **Stage 3.1 — Architecture Blueprint, Training Journey & Documentation Refresh (`COMPLETED`):**
       - Published [`docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) with a complete Mermaid + tensor-shape structural diagram of `PyrenoiaByteLM` (`74.73M`, `99.7%` active non-emb), a layer-by-layer map linking every component to `src/pyrenoia/`, [`docs/STUDY_GUIDE.md`](../docs/STUDY_GUIDE.md), and [`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md), the reproducible Stage 0→2 Polish recipe, and a 4-step **"Bring Your Own Languages"** customization guide.
       - Refreshed [`README.md`](../README.md), [`docs/STUDY_GUIDE.md`](../docs/STUDY_GUIDE.md) (Ch. 2 & Ch. 10), and [`docs/LOCAL_RESEARCH_GUIDE.md`](../docs/LOCAL_RESEARCH_GUIDE.md) to establish `coregrad-75m-byte v1.0` as the flagship and mark Phases 1–5.2 BPE cleanly as the historical baseline.
    2. [x] **Stage 3.2 — Interactive Multilingual Local Research Tool (`coregrad-Byte` + `EmbeddingGemma 2` — `COMPLETED`):**
       - Upgraded [`src/pyrenoia/tools/retriever.py`](../src/pyrenoia/tools/retriever.py) with **script-aware Unicode/Tibetan/CJK BM25 & SQLite FTS5** (diacritic folding, Tibetan *tsheg* syllables + bigrams, CJK bigrams/unigrams, non-ASCII sentence chunking, and `meta.json` vector auto-detection — verified `9/9` languages exact top-1 in [`tests/test_multilingual_retrieval.py`](../tests/test_multilingual_retrieval.py)).
       - Upgraded [`src/pyrenoia/app/cli.py`](../src/pyrenoia/app/cli.py) and [`scripts/research_cli.py`](../scripts/research_cli.py) for universal `PyrenoiaByteLM` / `PyrenoiaLM` loading, automatic flagship checkpoint discovery, auto-attached `EmbeddingGemma 2`, rich interactive slash commands (`/docs`, `/search`, `/sources`, `/trace`, `/calc`, `/examples`, `/help`), and a self-contained **9-language / 6-script public `--demo` library** ([`src/pyrenoia/app/demo.py`](../src/pyrenoia/app/demo.py)).
    3. [x] **Stage 3.3 — Private Multilingual Markdown Corpus Adaptation Workflow (`COMPLETED`):**
       - Built zero-dependency HTML-to-Markdown cleaner ([`src/pyrenoia/data/markdown_clean.py`](../src/pyrenoia/data/markdown_clean.py)) stripping `<span style=...>`, `<div>`, `<style>`, `<svg>`, comments, and base64 images while preserving headings, prose, Unicode scripts, and `<|...|>` protocol tags (also enabled by default during RAG indexing).
       - Built end-to-end local adaptation pipeline ([`src/pyrenoia/app/adapt.py`](../src/pyrenoia/app/adapt.py)) wired directly into [`scripts/research_cli.py`](../scripts/research_cli.py) (`add-corpus → train-corpus → eval-corpus → chat`), with SHA-256 dedup, 95/5 document-level train/val splitting, zero-copy public anchor symlinking, auto-generated same-script grounded RAG SFT trajectories, before/after BPB + anchor-retention verification, and full unit tests ([`tests/test_private_adapt.py`](../tests/test_private_adapt.py)).
    4. **Stage 3.4 — Public `v1.0.0` Release (GitHub Releases + PyPI + Hugging Face Hub — `HELD BY PHASE 5.4 QUALITY AUDIT`):**
       - Held until Phase 5.5 (`Revert-to-English`) achieves real-world interactive research, tool phrasing, and grounded RAG synthesis quality (see Phase 5.4 below).
    5. **Optional `v1.1` Multilingual Scale-Up (Deferred until after Phase 5.5 English-Only Quality Gate):**
       - Revisit multi-script expansion only after a single-language English core passes real-world open-KB RAG evaluation without hallucination or query corruption.

#### Phase 5.4 — Pre-Release Live Quality Audit (`FAILED QUALITY GATE — RELEASE HELD`)
- **Verdict:** **We did not achieve sufficient quality for a public release.** While locked synthetic benchmarks looked strong (`100%` Gate 2, `95.6%` `pyrenoia-DSL`, `32%` SQuAD EM / `48%` cite, `1.0170` 12-domain BPB), live interactive testing in `pyrenoia chat` and a controlled 6-probe non-templated side-by-side audit (`EN-125M` vs. `EN-32M-GRU` vs. `9LANG-75M-BYTE`) exposed two structural blockers:
  1. **Severe 9-Language Pretraining Dilution:** Splitting `75M` parameters and `9.82 GB` across 12 domains / 6 scripts left English with only **`~1.2 GB` (`~300M` tokens)** — `10×–20×` less English than `EN-32M-GRU` (`14 GB`) and `EN-125M` (`24 GB`) — and `~525–600 MB` per other language. None of the 9 languages reached the text-comprehension or generation quality previously achieved by English-only models.
  2. **SFT Query-Poisoning & Extractive-Span Overfitting (Affecting *All* Prior Models):** `_build_search_query` in [`src/pyrenoia/synthetic/public_tools.py`](../src/pyrenoia/synthetic/public_tools.py) prepended hidden SQuAD Wikipedia article titles (never present in the user's question) to `55,000` `search(query=...)` trajectories — teaching *every* model (`125M`, `32M`, and `75M`) to hallucinate random Wikipedia titles (e.g., `"Tucson, Arizona"`, `"Ann Arbor, Michigan"`, `"John, King of England"`, `"Biodiversity"`) at the start of real search queries, corrupting retrieval and triggering fabricated ("fantasy") answers. In addition, 3-word SQuAD spans and missing read-document-then-`calc` examples left open-ended synthesis brittle.

#### Phase 5.5 (Active) — Revert-to-English & Real-World Grounded Research Reset
Scale back expectations to **English-only** first, replace synthetic-template optimism with a real open-encyclopedia RAG testbed, fix the post-training data pipeline, and verify genuine real-world language comprehension and grounded synthesis before ever increasing language complexity again:
1. **Step 5.5.1 — Real Open-Corpus Wikipedia Lead-Paragraph Knowledge Base (`Option A: Simple English Wikipedia`) & `eval_real_research.py`:**
   - Download & index `wikimedia/wikipedia` (`20231101.simple`, CC BY-SA 3.0 / GFDL, `~200k–240k` clean lead paragraphs) into a local `HybridMarkdownIndex` (`data/index/simple_wiki_leads`, compiled BF16 `EmbeddingGemma 2` 256d MRL + SQLite FTS5) so RAG is tested against hundreds of thousands of real factual distractors rather than 3-doc toy fixtures.
   - Build [`scripts/eval_real_research.py`](../scripts/eval_real_research.py) scoring real messy queries live against the Simple Wikipedia index on **5 strict criteria**: (1) query cleanliness (zero hallucinated title prefixes / ungrounded tokens), (2) live retrieval hit rate, (3) factual answer accuracy & exact `[doc_id]` citation, (4) read-from-doc → `calc(...)` reasoning, and (5) strict anti-hallucination abstention when the KB lacks the answer.
   - Benchmark existing `EN-125M` (`6B`), `EN-32M-GRU` (`3.5B`), and `9LANG-75M-BYTE` baselines honestly on this suite.
2. **Step 5.5.2 — Fix SFT/RAG Pipeline & Fast English-Only Diagnostic on Existing `EN-125M` / `EN-32M-GRU` Bases:**
   - Remove the SQuAD title-leak bug in [`src/pyrenoia/synthetic/public_tools.py`](../src/pyrenoia/synthetic/public_tools.py) so every `search(query=...)` is derived strictly from the user's question.
   - Upgrade English-only SFT with real multi-sentence grounded synthesis, multi-hop Wikipedia lead QA (`HotpotQA`), read-passage-then-`calc` trajectories, clean conversational word-problem math, and calibrated abstention on near-miss distractors.
   - Run a fast (<1 hr) diagnostic SFT pass on existing `EN-125M` (`6B`) & `EN-32M-GRU` (`3.5B`) bases and re-score on `eval_real_research.py` to isolate how much failure was SFT data poisoning vs. base-model comprehension ceiling.
3. **Step 5.5.3 — English-Only Base-Model Scale-Up & Release Gate (Only After Step 5.5.2 Measurement):**
   - Based on Step 5.5.2 findings, train a focused **English-only** cognitive core (e.g., `~100M–150M` Outer-GRU `2+4×3+2` BPE on `10B–20B` clean English/code/math tokens) and iterate until `eval_real_research.py` and live `pyrenoia chat` against the Wikipedia KB reach genuine release quality.
   - Only after the English-only release bar is cleanly cleared, consider scaling the Wikipedia testbed (`20231101.en`) and re-introducing additional languages one at a time with strict no-regression checks.

---

### Phase 6 (Future Horizon): Formal Knowledge & Verified Neuro-Symbolic Interfacing
Extend the cognitive-core thesis from *unstructured prose knowledge* (Markdown / `search`) to **formalized, typed, and executable knowledge** (ontologies, databases, codebases, and proof assistants like **Lean 4**), keeping the core compact while external engines serve as both library and infallible verifier:

1. **Phase 6.1 (Tier 1 — Mounted Formal Knowledge Bases Inside `coregrad-DSL`):**
   - Extend `coregrad-DSL` with mounted local **Datalog / Horn / ontology & SQLite stores** (`prove(kb="...", ...)`, `kb_query(...)`, read-only `sql("...")`) indexed both semantically (`EmbeddingGemma 2`) and by predicate/schema signature.
   - `search` retrieves only the relevant axioms/schemas (~50–100 tokens), while `coregrad-DSL` executes exact deduction/aggregation — building directly on our `98.8%` `coregrad-DSL` accuracy with zero extra parameter overhead.
2. **Phase 6.2 (Tier 2 — Typed Signature Search & Stateful Verifier Loop — Lean 4 / Python / SQL):**
   - Extend `search` to index formal libraries by **both docstring semantics and exact type signatures / AST identifiers** (e.g., Lean 4 Mathlib declarations or local codebase APIs).
   - Add a stateful formal verifier/REPL tool (`verify(lang, code)` / interactive Lean 4 tactic stepping via Pantograph/LeanDojo) so the core works in short, compiler-checked turns (emit 1 tactic or typed snippet → read exact remaining proof goal or type error → repair or conclude).
   - Unlock **zero-hallucination formal verification**, automatic **RLVR (GRPO)** programmatic rewards from kernel/compiler pass-fail, and fast **test-time beam/MCTS tactic search** (leveraging our tiny core's high tokens/sec throughput).
3. **Phase 6.3 (Tier 3 — `coregrad-DSL` as Universal Typed Glue Layer):**
   - Unify pluggable formal backends (`prove`, SymPy, `kb_query`, `sql`, `lean`, isolated `py`) behind `coregrad-DSL` so the cognitive core masters one compact orchestration syntax while outsourcing both unstructured libraries (Phase 3) and formal mathematics/software libraries (Phase 6).
4. **Phase 6 Architectural Note — Revisit 2-Stage Hierarchical H-Net + Entropy-Adaptive Stage 1:**
   - In our Phase 5.3B routing A/B ([`EXPERIMENTS.md`](../docs/EXPERIMENTS.md) §5.5), 2-stage H-Net (`1` byte enc → `R0≈2.5` → `1` full-context mid enc → `R1≈2.5` → `4×3` GRU core) was **9% faster** and beat 1-stage by **`−0.116 BPB` on `code`** and **`−0.037 BPB` on `finemath`** thanks to full-sequence lexeme-level copy-induction attention and 2-level formal syntax compression (while fixed `R1=2.5` over-compressed Chinese). When scaling formal/Lean/code workloads in Phase 6, revisit **2-stage H-Net with an entropy-adaptive Stage-1 router** so formal languages get the full 2-stage boost without over-compressing high-entropy ideographic scripts.

#### Optional Extensions (Deferred / Opt-In)
1. **Self-Contained Native-Space Embedder (`coregrad-doc-embed`):** Contrastively align a compact document encoder into `coregrad`'s frozen `final_norm(h_L)` query space. *Documented tradeoff:* cannot match a trillion-token generalist embedder (`google/embeddinggemma-2`) on rare domain/user entities without continued domain training over a user's corpus; hybrid `EmbeddingGemma 2` + BM25 remains the recommended default.
2. **Remaining Phase 4A Ablations:** Cognitive Core Purity A/B (`0%` vs. `45%` `edu-en`) and GQA KV-bank injection verification on looped `32m-looped16-gru` checkpoints.
3. **Zero-Training Personal Research (Default) & Opt-In Local Adaptation:** Run `coregrad index <local-markdown-dir> --use-embeddinggemma2` + `coregrad chat` against any private Markdown library with zero retraining; optionally hook private local corpora via gitignored `configs/sources.local.yaml` (strictly outside git).

---

## 5. Risks, Mitigations & Partial-Success Guarantees

| Risk | Likelihood | Mitigation | Graceful Fallback |
| :--- | :---: | :--- | :--- |
| **Looped weight/activation explosion & repetition attractors** | *Mitigated* | Fixed Muon aspect scaling + full WD + Outer GRU Depth-RNN (`2+4×3+2`) + live 4-vital early-warning monitor (`wRMS`, `actRMS`, `loop_cos`, `rep4`) | Verified stable to `wRMS ≈ 0.08–0.10`, `actRMS ≈ 6–12`, `T=0.7` rep4 halved vs. dense |
| **$p^D$ BPE subword drift in multi-step English CoT** | High (at ≤ 50M) | Compact `coregrad-LoT` symbolic bindings + deterministic `calc("prove(...)")` offloading in `coregrad-DSL` | Offload formal chaining and algebra to `coregrad-DSL` so the model only parses & synthesizes |
| **Overfitting to synthetic templates** | Medium–High | Mix 3 diverse public tool datasets + general chat SFT, randomize synthetic phrasings, replay pretraining data, evaluate on locked OOD SQuAD v2 & GSM8K | Interleaved WSD replay (Phase 5.2 Branch B) preserves general language fluency alongside tool syntax |
| **Single-GPU wall-clock fatigue** | Medium | WSD schedule with reusable `1.2B` plateaus; validate all architecture/optimizer hypotheses at `100M–300M` (`18–55 min`) before scaling | `32m-looped16-gru` at `1.5B` tokens takes only ~4.5 hrs end-to-end on one RTX 4070 Ti |
| **12 GB VRAM OOM at 2048–4096 context** | Low | BF16 + Flash SDPA + gradient accumulation + optional activation checkpointing (`32m-looped16-gru` uses `7.57 GB` at `mb=8, ctx=2048`) | Enable activation checkpointing for `4096` context extension or `125M` multilingual scale-up |

---

## 6. Current Status & Immediate Next Steps

- **Completed & Verified on `main`:** Phases 0–4C, Phase 5.1 (`pyrenoia-DSL`), Phase 5.2 (`32m-gru` `3.5B` BPE reference), Phase 5.3A / Gate 4 (`PASSED`), Phase 5.3B Stages 0–3.3 (`pyrenoia-75m-byte` + Rich TUI + compiled BF16 `EmbeddingGemma 2` + script-aware BM25 + Markdown adaptation workflow).
- **Phase 5.4 Quality Gate:** **Release held** — live interactive research testing and a side-by-side non-templated audit showed that neither the 9-language byte core (`~1.2 GB` EN dilution) nor the earlier English-only SFT checkpoints (poisoned by SQuAD Wikipedia-title leakage in `_build_search_query`) meet real-world release quality for tool phrasing and grounded factual synthesis.
- **Immediate Next Steps (Phase 5.5 — Revert-to-English Reset):**
  1. **Step 5.5.1:** Build the open **Simple English Wikipedia lead-paragraph KB** (`wikimedia/wikipedia` `20231101.simple`, `~200k–240k` leads in `data/index/simple_wiki_leads`) and [`scripts/eval_real_research.py`](../scripts/eval_real_research.py), then benchmark existing `EN-125M`, `EN-32M-GRU`, and `9LANG-75M` baselines.
  2. **Step 5.5.2:** Fix `_build_search_query` title leakage and rebuild English-only RAG/reasoning SFT (clean queries, full-sentence faithful synthesis, `HotpotQA` multi-hop, doc-then-`calc`, clean word math); run a fast SFT diagnostic on existing `EN-125M` & `EN-32M-GRU` bases.
  3. **Step 5.5.3:** Scale up the English-only base model (`~100M–150M` Outer-GRU `2+4×3+2` BPE, `10B–20B` English/code/math tokens) and iterate until `eval_real_research.py` and live `pyrenoia chat` pass genuine release quality.
