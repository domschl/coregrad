# `pyrenoia` Plan 003: Scaled Semantic Cognitive Core (`v3`)
### `d=1024` Outer-GRU Architecture, Wikipedia-Enriched Pretraining Mix, & Verifier-Gated Semantic Reasoning

> *Drafted ahead of the [`002_plan.md` §5](002_plan.md) Stage 2.5 Fast Isolation Test. Final hyperparameter and data-ratio adjustments will be locked immediately after reviewing Stage 2.5 results.*

---

## 0. Purpose & Entry Gate

[`002_plan.md`](002_plan.md) proved that our `65.23M` (`54.74M` non-embedding) `4 + [4×3] + 4` Outer-GRU model (`ctx=4096`) masters symbolic tool execution (**`100.0%` `pyrenoia-DSL`**, `160/160`), clean live retrieval (**`95.0%` `R@3`** over `209,666` Simple Wikipedia leads, **`0` hallucinated citations**), and entity-matched abstention (**`100.0%`** `8/8`), while pushing SQuAD v2 EM to **`60.0%`** and Wiki 1-hop to **`58.3%`**.

However, forensic analysis after Stage 2.3/2.4 showed that short post-hoc polish or RLVR passes cannot solve the remaining gap on **multi-part synthesis, multi-turn `search → calc` composition (`0/8`), proportional/multi-step word math (`37.5%–50%`), and crisp conceptual world knowledge (`c_stack_queue`)**. Those deficits stem from three root causes:
1. **Mechanical SFT shortcuts** (7-word regex stopword queries, placeholder 1-line `<|think|>`, and single-span verbatim sentence pasting in [`public_tools.py`](../src/pyrenoia/synthetic/public_tools.py)),
2. **Semantic & compositional capacity saturation at `65M`** (`54.7M` non-embedding plateaued at `~0.870` BPB across `5.6B → 8.5B` tokens), and
3. **Pretraining corpus imbalance** (`0%` English Wikipedia alongside `25%` synthetic `Cosmopedia` memorized down to `0.581` BPB vs. `1.023` on `edu-en`).

**Entry Sequence:**
1. Complete **Stage 2.5 Fast Isolation Test** in [`002_plan.md` §5](002_plan.md) (`v3_semantic` verifier-gated teacher SFT annealed onto archived `65M Stage A` in `~5.5h`) to isolate exact SFT-data gains from `65M` capacity/pretrain limits.
2. Fold any empirical corrections from Stage 2.5 into §§2–4 below.
3. Execute **Plan 003** end-to-end to clear the `v1.0.0` Open-KB Release Gate with margin.

---

## 1. Architectural Design & Reasoning (`1×` RTX 4070 Ti `12 GB` Envelope)

### 1.1 What Is Already Proven (Retained Unchanged)
- **`n_1 + [core × 3] + n_2` Outer-GRU Depth-RNN:** Sharing core weights `3×` with prelude re-injection and gated recurrent updates delivered `100.0%` unseen-vocabulary `pyrenoia-DSL` and beat `125M` dense at ¼ the size, with bounded weight/activation RMS across `9.5B` tokens (`loop_emb` AdamW decay fixed in [`optim.py`](../src/pyrenoia/train/optim.py)).
- **`16,384`-Token English BPE (`tie_embeddings: true`):** Gives `~4×` sequence compression over UTF-8 bytes while spending **`~90%` of physical parameters on non-embedding reasoning and semantic layers** (vs. `32k–128k` tokenizers that burn `35%–60%` of a compact model's budget in the embedding table).
- **Externalized Retrieval + Symbolic Offloading:** `EmbeddingGemma 2` (`256d` MRL) + SQLite FTS5 BM25 + `pyrenoia-DSL` keeps encyclopedic storage and arithmetic/algebra out of model weights so model capacity is dedicated strictly to **language comprehension, planning, and synthesis**.

### 1.2 Why Scale Width First (`d=640 → d=1024`) + Slight Coda Asymmetry
In `002`, sequential reasoning depth (`20` effective layers) was *not* the bottleneck on structured tasks (`100%` DSL). What failed on natural English (`"15% of 320"`, multi-step discount+tax state tracking, distinguishing stacks/queues from trees, holding two retrieved passages + a two-part question in working memory) is **residual-stream bandwidth (`d_model`) and SwiGLU semantic capacity (`d_ff`)**:
1. **Wider Residual Workspace (`d_model = 1024`, `d_ff = 2816`):** Increases per-layer associative and working-memory capacity by **`2.6×`** over `d=640/1664`, crossing the `~135M–180M` non-embedding threshold where small LMs stop conflating neighboring concepts and reliably bind multi-clause English relations into tool arguments.
2. **FlashAttention-Optimal `4:1` GQA (`n_heads = 16, n_kv_heads = 4, head_dim = 64`):** Keeps `head_dim = 64` (optimal RTX 40-series Tensor Core tile), cuts `ctx=4096` KV-cache & K/V projection parameters by `60%` relative to `002`'s `2:1` GQA, and redirects those saved parameters into SwiGLU (`d_ff = 2816 = 22 × 128`).
3. **Prelude / Loop / Coda Balance (`4 + [4×3] + 4` vs. `4 + [5×3] + 5`):** Stage 2.1 (`EXPERIMENTS.md §5.7`) showed two consistent laws: (a) deeper full-context interfaces (`n_1 = 4, n_2 = 4`) decisively beat `2 + [4×3] + 2`, and (b) **coda-heavy asymmetry (`n_2 ≥ n_1`)** improves translating latent loop states back into fluent, multi-fact English prose.
4. **Longer-Range RoPE (`rope_theta: 50000.0`):** Multi-turn `search → search → calc` trajectories routinely span `1,800–3,500` tokens of JSON `<|result|>` passages. Raising `rope_theta` from `10,000` to `50,000` sharpens cross-passage token resolution across the full `4096` window (and supports `8k` inference extension if needed).

### 1.3 Candidate Topologies (Exact `PyrenoiaLM` Parameter & FLOP Counts)

| Candidate | Topology (`n_1 + [core×3] + n_2`) | `d_model / d_ff` | Heads (`Q/KV`) | Physical Params | Non-Emb Params (`%`) | Eff. Layers | Dense-Eq Params | Est. 4070 Ti Speed (`ctx=4096`) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *`002` Baseline* | `4 + [4×3] + 4` | `640 / 1664` | `10 / 5` | `65.23M` | `54.74M` (`83.9%`) | `20` | `98.99M` | `50.4k tok/s` (`4.35B/day`) |
| **Option A (Fallback)** | `5 + [5×3] + 5` | `896 / 2432` | `14 / 7` | `152.11M` | `137.43M` (`90.3%`) | `25` | `238.37M` | `~25k tok/s` (`~2.2B/day`) |
| **Option B (Fast `d=1024`)** | **`4 + [4×3] + 4`** | **`1024 / 2816`** | **`16 / 4`** | **`156.27M`** | **`139.49M` (`89.3%`)** | **`20`** | **`242.26M`** | **`~26–28k tok/s` (`~2.3B/day`)** |
| **Option C (Recommended)** | **`4 + [5×3] + 5`** | **`1024 / 2816`** | **`16 / 4`** | **`178.82M`** | **`162.04M` (`90.6%`)** | **`24`** | **`287.36M`** | **`~21–23k tok/s` (`~1.9B/day`)** |

> **Default Selection Reasoning:** **Option C (`178.82M` physical / `162.04M` non-emb, `287.36M` dense-eq, `4 + [5×3] + 5`)** triples non-embedding semantic capacity (`2.96×` over `002`), expands recurrent depth to `15` core steps (`5×3`), and gives an extra coda layer (`n_2 = 5`) for multi-sentence grounded synthesis while fitting well inside `12 GB` VRAM in BF16 (`micro_batch=1..2`, selective `activation_checkpointing` only if needed). Before launching Stage 3.2, we will run a `10`-minute throughput/VRAM benchmark comparing **Option B** vs. **Option C** on the RTX 4070 Ti.

### 1.4 Optimizer & Width-Scaling Stability
- **Muon Width Invariance:** In [`src/pyrenoia/train/optim.py`](../src/pyrenoia/train/optim.py), semi-orthogonal Newton-Schulz updates use aspect-ratio scaling `scale = max(1, d_out / d_in)**0.5`, which keeps spectral/activation update magnitude `O(muon_lr)` invariant to hidden width `d_model` (equilibrium matrix RMS scales cleanly as `~1 / sqrt(d_in)`). Thus **`muon_lr = 0.015, weight_decay = 0.05`** transfers directly from `d=640` to `d=1024` without explosion.
- **AdamW Embedding / Norm Scaling:** Scale AdamW `peak_lr` gently with `1 / sqrt(d_model)` (`8.0e-4 → 6.0e-4`, `min_lr = 6.0e-5`), with `loop_emb` included in `decay_params` from step `0`.

---

## 2. Pretraining Corpus Upgrade (`~14B–16B` Clean English Pool)

### 2.1 Fixing the `002` Knowledge & Style Imbalance
In `002`, `cosmo` (`25%`) reached `0.581` BPB while `edu-en` sat at `1.023` BPB, and the shard pool contained **`0%` Wikipedia** — starving the base model of dense, non-verbose factual/entity definitions (`stack` vs. `queue`, historical timelines, physical constants/formulas).

### 2.2 Rebalanced `v3` Pretraining Mixture

| Domain | Source (`Open License`) | `002` Weight | **`003` Weight** | Role & Reasoning |
| --- | --- | :---: | :---: | --- |
| `edu-en` | `HuggingFaceFW/fineweb-edu` (high-score) | `45%` | **`45%`** | Broad analytical, scientific, and expository English prose backbone. |
| `wiki-en` | `wikimedia/wikipedia` (`20231101.en`, full clean articles, `CC-BY-SA`) | `0%` | **`20%`** | **New:** `~3.5B+` tokens of crisp, factual entity/concept/historical/CS world knowledge; eliminates verbose textbook confabulation. |
| `finemath` | `HuggingFaceTB/finemath` (`4+` / `3+`) | `13%` | **`15%`** | Quantitative, algebraic, and proportional English reasoning (`%`, rates, multi-step derivations). |
| `code-starcoder` | Clean Python / Markdown / CS subset | `17%` | **`12%`** | Algorithmic structure, data structures, and exact symbolic syntax priors for `pyrenoia-DSL`. |
| `cosmo` | `HuggingFaceTB/cosmopedia` | `25%` | **`8%`** | Trimmed `3×` to prevent synthetic boilerplate memorization while keeping instructional variety. |

---

## 3. Data & Staged Training Architecture (`~13.5B` Total Tokens)

### 3.1 Verifier-Gated Semantic Reasoning Data (`v3_semantic`, Validated in `002` Stage 2.5)
All tool/reasoning trajectories used in Stage 3.A and Stage 3.B enforce four non-negotiable rules (replacing mechanical regex/extractive normalizers):
1. **Semantic Entity/Concept Queries:** Queries target clean canonical entities/concepts (`search("World War II")` → `search("Apollo 11")`), never stopword-stripped question prefixes.
2. **Causal Multi-Step `<|think|>` Traces:** `<|think|>` explicitly tracks sub-goals, extracted `doc_id` facts/numbers, missing hops, and exact `calc(...)` formulas before emitting any tool call or final answer.
3. **Full Multi-Part Synthesis & Multi-Turn `search → [search] → calc`:** Answers address *every* clause of multi-part questions in natural prose with verified `<|cite|>doc_id<|/cite|>` tags, and seamlessly chain `1–2` searches into `calc(...)` whenever arithmetic comparison is asked.
4. **100% Deterministic Verification + Sharp Routing Boundaries:** Every `search` hit comes from real BM25/hybrid retrieval, every `calc`/`dsl` result is executed by `safe_dsl`, every `<|cite|>` ID is verified in `<|result|>`, self-contained math/formulas route strictly to `calc(...)` (never `search`), and direct conceptual chat uses verified analytical STEM/CS explanations rather than roleplay.

### 3.2 Three-Stage Early-Mixing Schedule (`~6–7 Days` on `1×` RTX 4070 Ti)
1. **Stage 3.A — Semantic-Interleaved WSD Plateau (`0 → 12.0B` tokens):**
   - `92.5%` `v3` English corpus (`edu-en` + `wiki-en` + `finemath` + `code` + `cosmo`) + **`7.5%` (`~900M` tokens, `≤ 2` epochs)** packed `4096`-token semantic + procedural reasoning stream.
   - **Why:** Mixing *real* multi-step `<|think|>` + `search → calc` + `pyrenoia-DSL` trajectories from step `0` puts continuous gradient pressure on the `5×3` Outer-GRU loop to build semantic decomposition circuits alongside world knowledge (`loop_cos < 0.85`).
2. **Stage 3.B — Interleaved WSD Cosine Cooldown (`12.0B → 13.5B` tokens, `+1.5B`):**
   - Branch from archived `Stage 3.A` plateau (`cosine` decay `6.0e-4 → 6.0e-5`, `75%` `v3` corpus replay + `25%` curated `v3_semantic` SFT `~3` epochs) for sharp grounded synthesis and zero base BPB forgetting.
3. **Stage 3.C — Online Verifiable GRPO Calibration (`Optional, 150–250 steps`):**
   - Applied *only* after Stage 3.B already achieves strong pass@6 across all categories, to polish abstention/routing boundaries on live `simple_wiki_leads` without eroding syntax or `R@3`.

---

## 4. Calibration Checklist From `002` Stage 2.5 Gate

Before starting Stage 3.2 training, review `pyrenoia_65m_en_v2_stageB_v3_semantic` results and lock these knobs:
- [ ] **Query & Routing Attribution:** Did `v3_semantic` SFT eliminate self-contained math → `search()` mis-routing and 7-word query truncation on `65M`? *(If any category still leaks, tighten contrast pairs before building the Stage 3.A stream.)*
- [ ] **`<|think|>` Length vs. `ctx=4096` Budget:** Check token length distribution of multi-hop `search → search → calc` traces so `k=3` Wikipedia leads + causal `<|think|>` never clip `<|cite|>` near `4096` tokens.
- [ ] **Option B (`156M`, `20` eff L) vs. Option C (`179M`, `24` eff L):** Pick final topology based on live RTX 4070 Ti BF16 tok/s + VRAM benchmark and how severe `65M`'s remaining compositional gap is after Stage 2.5.
- [ ] **Nested Fast/Slow Loop A/B Probe (`300M` tok, iso-param / iso-FLOP):** Compare flat `4 + [4×3] + 4` (`20` eff L) vs. HRM-style nested `4 + [[L(2)×2 → H(2)] × 2] + 4` (`20` eff L, dual `h_L` fast scratchpad + `h_H` slow plan Outer-GRU states) at `d=640` (`~65M`, `~90 min`) against Stage 2.1 Arm 6 (`0.9130` BPB baseline) before locking the Plan 003 core loop design.
- [ ] **Semantic Objectives & Mixing Curriculum:** Decide after Stage 2.5 whether to enable Multi-Token Prediction (MTP) / prelude latent alignment (`EmbeddingGemma 2`) and upgrade Stage 3.A to a progressive 3-phase bridge-mixed curriculum (`5% → 12–15% → 30%` + non-tool analytical Q&A bridge prose).

---

## 5. Execution Roadmap & Release Gate

| Stage | Deliverable | Status |
| --- | --- | :---: |
| **Stage 3.0** | **Post-`2.5` Calibration, Nested Fast/Slow `300M` Probe, & Hardware Benchmark:** Review [`002_plan.md` §5](002_plan.md) isolation test results; run a `300M`-token (`~90 min`) A/B probe comparing flat `4+[4×3]+4` vs. HRM-style nested fast/slow `4+[[L(2)×2→H(2)]×2]+4` at `d=640`; benchmark Option B (`156M`) vs. Option C (`179M`) throughput/VRAM at `ctx=4096`; lock final config & mixing schedule. | **PENDING `2.5`** |
| **Stage 3.1** | **`wiki-en` Shard Tokenization & Semantic Stream Build:** Tokenize clean `wikimedia/wikipedia` (`20231101.en`) into `16k`-BPE `.bin` shards; build `ctx=4096` Stage 3.A semantic+procedural memmap stream + refined `v3_semantic` Stage 3.B dataset (`0` unverified citations/calcs). | **PENDING** |
| **Stage 3.2** | **Stage 3.A Plateau (`12.0B` tok) + Stage 3.B Cooldown (`+1.5B` tok):** Train `pyrenoia_179m_en_v3` (or `156m`) end-to-end with live monitor tracking (`BPB`, `loop_cos`, `loop_gate`, `wRMS`, `actRMS`). | **PENDING** |
| **Stage 3.3** | **Full Benchmark Audit & Optional Stage 3.C RLVR:** Run `eval_real_research.py` (`209k` Simple Wiki + optional `500k` Full Wiki leads), `Gate 2`, `pyrenoia-DSL`, `OOD`, and interactive `pyrenoia chat`; clear all Stage 2.6 / `v1.0.0` release thresholds (`≥70%` Wiki 1-hop, `≥50%` Wiki multihop+`calc`, `≥75%` word math, `≥75%` anti-fantasy, `≥75%` conceptual chat, `≥98%` Gate 2 & DSL). | **GATE** |
