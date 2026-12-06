# `pyrenoia` Plan 003: Scaled Semantic Cognitive Core (`v3`)
### `d=1024` Outer-GRU Architecture, Wikipedia-Enriched Pretraining Mix, & Verifier-Gated Semantic Reasoning

> *Updated after [`002_plan.md` §5](002_plan.md) Stage 2.5 Fast Isolation Test ([`EXPERIMENTS.md §5.10`](../docs/EXPERIMENTS.md)). Stage 3.0 is now active with the `300M`-token HRM-style fast/slow nested loop A/B probe before locking the final Plan 003 configuration.*

---

## 0. Purpose & Stage 2.5 Gate Outcome

[`002_plan.md`](002_plan.md) proved that our `65.23M` (`54.74M` non-embedding) `4 + [4×3] + 4` Outer-GRU model (`ctx=4096`) masters symbolic tool execution (**`100.0%` `pyrenoia-DSL`**, `160/160`), clean live retrieval (**`95.0%` `R@3`** over `209,666` Simple Wikipedia leads, **`0` hallucinated citations**), and entity-matched abstention (**`100.0%`** `8/8`), while pushing SQuAD v2 EM to **`60.0%`**.

In **Stage 2.5** (`pyrenoia_65m_en_v2_stageB_v3_semantic`, `9.5B` total tokens), swapping only the SFT mix to `21,497` verifier-gated `Qwen2.5-7B` teacher trajectories on the frozen `65M Stage A` plateau yielded a **decisive attribution**:
1. **SFT Redesign Unlocked Multi-Hop + `calc` (`0.0% → 75.0%`):** Live Wikipedia multi-hop+`calc` jumped **`0/8 → 6/8`**, valid Wiki citations **`80% → 95%`**, OOD SQuAD citing **`70% → 94%`**, and Gate 2 retrieval **`50% → 60%`** — proving semantic entity queries and causal `<|think|>` traces work even at `65M`.
2. **SFT Category Proportions Caused Three Fixable Regressions:** Over-weighting `search→calc` relative to plain 1-hop (`5k`) and abstention (`2.5k`) induced spurious post-search `calc()` on 1-hop facts (`41.7%`) and abstain traps (`25.0%`); keeping direct conceptual chat at `6.1%` (`5k/81.6k`) pushed `direct_chat` (`0/4`) into `search()`; and scalar `word_math_direct` (`6k` + `13.8k` GSM8K) outvoted `let`-binding `pyrenoia-DSL` syntax (`bindings: 100% → 0%`).
3. **Confirmed `65M` World-Knowledge & Semantic Ceiling:** Even when `c_stack_queue` routed directly without tools, `65M` still hallucinated *"A stack is a singletoned object..."*, and `word_math` (`25%`) mis-translated simple English percentages/rates — confirming the need for **Wikipedia-enriched pretraining (`20%`)**, **`d=1024` (`~156M–179M`) capacity scaling**, **progressive bridge-mixed training**, and **testing HRM-style fast/slow nested loops (Stage 3.0)**.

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
| **Option B (Fast `d=1024`)** | `4 + [4×3] + 4` | `1024 / 2816` | `16 / 4` | `156.27M` | `139.49M` (`89.3%`) | `20` | `242.26M` | `~26–28k tok/s` (`~2.3B/day`) |
| **Option C (Deep Loop)** | `4 + [5×3] + 5` | `1024 / 2816` | `16 / 4` | `178.82M` | `162.04M` (`90.6%`) | `24` | `287.36M` | `~21–23k tok/s` (`~1.9B/day`) |
| **Option D (Recommended, Arm 8 Winner)** | **`4 + [4×2] + 8`** | **`1024 / 2816`** | **`16 / 4`** | **`201.37M`** | **`184.59M` (`91.7%`)** | **`20`** | **`242.26M`** | **`~26–28k tok/s` (`~2.3B/day`)** |

> **Default Selection Reasoning (Updated Post-Arm 8/9):** In Stage 3.0's 4-arm iso-FLOP study ([`EXPERIMENTS.md §5.12`](../docs/EXPERIMENTS.md)), **`4 + [4×2] + 8` (`Arm 8`, `0.9089` BPB)** beat both `4 + [4×3] + 4` (`Arm 6`, `0.9130`) and `20L` Dense (`Arm 9`, `0.9100`) at identical `20` effective layers (`58.5k tok/s`). Scaling that winner to `d=1024` (**Option D, `201.37M` physical / `184.59M` non-emb**) delivers **`+45.1M` (`+32%`) more unique semantic/coda parameters than Option B** at the **exact same `tok/s`**, while retaining an active `4×2` Outer-GRU core. Before launching Stage 3.2, we will run a quick `ctx=4096` throughput/VRAM benchmark of **Option D** (`+` optional **Option C**) on the RTX 4070 Ti.

### 1.4 Optimizer & Width-Scaling Stability
- **Muon Width Invariance:** In [`src/pyrenoia/train/optim.py`](../src/pyrenoia/train/optim.py), semi-orthogonal Newton-Schulz updates use aspect-ratio scaling `scale = max(1, d_out / d_in)**0.5`, which keeps spectral/activation update magnitude `O(muon_lr)` invariant to hidden width `d_model` (equilibrium matrix RMS scales cleanly as `~1 / sqrt(d_in)`). Thus **`muon_lr = 0.015, weight_decay = 0.05`** transfers directly from `d=640` to `d=1024` without explosion.
- **AdamW Embedding / Norm Scaling:** Scale AdamW `peak_lr` gently with `1 / sqrt(d_model)` (`8.0e-4 → 6.0e-4`, `min_lr = 6.0e-5`), with `loop_emb` included in `decay_params` from step `0`.

### 1.5 Stage 3.0 Architecture & Objective Probes (Before Locking `v3`)
- **HRM-Style Fast/Slow Nested Outer-GRU Probe (`Arm 7`, `300M` tok, iso-param / iso-FLOP):** Test `loop_mode: "nested_gru"` (`4 + [[L(2)×2 → H(2)] × 2] + 4 = 20` eff layers at `d=640`) against Arm 6 (`4 + [4×3] + 4`, `0.9130` BPB) to evaluate whether dual-timescale fast scratchpad (`h_L`) + slow plan (`h_H`) states improve convergence and multi-step state tracking without throughput loss.
- **Semantic Auxiliary Objectives (Under Consideration for Stage 3.2):** Multi-Token Prediction (`MTP`, `t+1..t+4` during training, zero inference cost) and/or prelude latent alignment against frozen `EmbeddingGemma 2` (`256d`) to encourage clause/concept-level representations beyond 1-token cross-entropy.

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

### 3.1 Verifier-Gated Semantic Reasoning Data (`v3_semantic`, Calibrated From Stage 2.5)
All tool/reasoning trajectories used in Stage 3.A and Stage 3.B enforce four non-negotiable rules (replacing mechanical regex/extractive normalizers), **plus three mandatory Stage 2.5 mix calibrations**:
1. **Semantic Entity/Concept Queries:** Queries target clean canonical entities/concepts (`search("World War II")` → `search("Apollo 11")`), never stopword-stripped question prefixes.
2. **Causal Multi-Step `<|think|>` Traces:** `<|think|>` explicitly tracks sub-goals, extracted `doc_id` facts/numbers, missing hops, and exact `calc(...)` formulas before emitting any tool call or final answer.
3. **Full Multi-Part Synthesis & Multi-Turn `search → [search] → calc`:** Answers address *every* clause of multi-part questions in natural prose with verified `<|cite|>doc_id<|/cite|>` tags, and seamlessly chain `1–2` searches into `calc(...)` whenever arithmetic comparison is asked.
4. **100% Deterministic Verification + Sharp Routing Boundaries:** Every `search` hit comes from real BM25/hybrid retrieval, every `calc`/`dsl` result is executed by `safe_dsl`, every `<|cite|>` ID is verified in `<|result|>`, self-contained math/formulas route strictly to `calc(...)` (never `search`), and direct conceptual chat uses verified analytical STEM/CS explanations rather than roleplay.
5. **Stage 2.5 Mix Calibrations:**
   - **Plain 1-Hop & Abstention Dominance:** Keep `wiki_1hop_multipart` (`2×–3×` relative to `wiki_calc`) and `abstain_entity_clean` (`≥ 10k` effective rows) dominant over `search→calc` so factual questions and unanswerable traps never trigger spurious `calc(...)`.
   - **No-Tool Direct Chat Floor (`12–15%`):** Raise `conceptual_qa_direct` / analytical Q&A share from `6.1% → 12–15%` so direct conceptual queries do not leak into `search()`.
   - **Preserve `pyrenoia-DSL` `let`-Bindings (`100%`):** Balance `dsl-bindings` against scalar `word_math_direct` (and include `let`-binding multi-step math trajectories) so scalar `calc()` chains never overwrite `let`-binding syntax.

### 3.2 Progressive 3-Phase Bridge-Mixed Curriculum (`~13.5B` Total Tokens, `~6–7 Days` on `1×` RTX 4070 Ti)
Replacing Stage 3.A's flat `7.5% → 25%` jump with a progressive curriculum plus non-tool analytical bridge prose:
1. **Stage 3.A1 — World-Knowledge & Core Foundation (`0 → 4.0B` tokens):**
   - `95%` `v3` English corpus (`edu-en` + `wiki-en` + `finemath` + `code` + `cosmo`) + `5%` lightweight unique-seed procedural + analytical Q&A bridge prose so entity/concept geometry stabilizes cleanly first.
2. **Stage 3.A2 — Cognitive Integration (`4.0B → 11.5B` tokens):**
   - Ramp active reasoning/bridge mix to **`12–15%`** (`≥ 75%` unique-seed procedural + semantic reading/math + non-tool analytical STEM/CS Q&A bridge prose, keeping every item `≤ 2–3` epochs) so the looped core builds multi-step decomposition circuits while representations remain plastic.
3. **Stage 3.B — Interleaved WSD Cosine Cooldown (`11.5B → 13.5B` tokens, `+2.0B`):**
   - Branch from archived `Stage 3.A` plateau (`cosine` decay `6.0e-4 → 6.0e-5`, `65–70%` highest-signal `edu-en + wiki-en + finemath` replay + **`30–35%` calibrated `v3_semantic` SFT**) for sharp grounded synthesis and zero base BPB forgetting.
4. **Stage 3.C — Online Verifiable GRPO Calibration (`Optional, 150–250 steps`):**
   - Applied *only* after Stage 3.B already achieves strong pass@6 across all categories, to polish abstention/routing boundaries on live `simple_wiki_leads` without eroding syntax or `R@3`.

---

## 4. Calibration Checklist From `002` Stage 2.5 Gate

- [x] **Query & Routing Attribution (Stage 2.5 Completed):** `v3_semantic` SFT unlocked `0% → 75%` `wiki_multihop_calc`, `70% → 94%` SQuAD citing, and `50% → 60%` Gate 2 retrieval, while isolating 3 mix-balance fixes (§3.1.5) and confirming `65M`'s semantic/world-knowledge ceiling.
- [x] **`<|think|>` Length vs. `ctx=4096` Budget (Stage 2.5 Verified):** `21,497` teacher traces measured `p50=745`, `p95=1,524`, `p99=1,728`, `max=2,233` tokens (`0.00% > 4096`).
- [x] **Nested Fast/Slow Loop A/B Probe (`Arm 7`, `300M` tok, iso-param / iso-FLOP):** Completed [`EXPERIMENTS.md §5.11`](../docs/EXPERIMENTS.md). `nested_gru` (`4+[[L(2)×2→H(2)]×2]+4`, `0.9149` BPB, `54.6k tok/s`, `6.27 GB`, `41.7%` 4-way) tied Arm 6 (`0.9130` BPB, `58.0k tok/s`, `5.87 GB`, `9.1%` `rep4`) within `0.0019` BPB with steeper slope (`-0.1679`) and cooler `actRMS` (`11.7` vs `14.9`), but did not beat flat `Outer-GRU` on BPB or speed → **retain flat `Outer-GRU` as Plan 003 default**.
- [x] **Iso-FLOP Loop-Allocation Study (`Arm 8` & `Arm 9`, `300M` tok, `L=20`):** Completed [`EXPERIMENTS.md §5.12`](../docs/EXPERIMENTS.md). **`4 + [4×2] + 8` (`Arm 8`, `0.9089` BPB, `58.5k tok/s`, `5.99 GB`)** beat `60%` loop (`Arm 6`, `0.9130`), `nested_gru` (`Arm 7`, `0.9149`), and `20L` Dense (`Arm 9`, `0.9100`, `60.5k tok/s`), locking **`4 + [4×2] + 8` (`Option D`, `201.4M`)** as the leading Plan 003 candidate.
- [ ] **Option D (`201M`, `4+[4×2]+8`) `ctx=4096` Hardware Benchmark + Auxiliary Objectives:** Measure live RTX 4070 Ti BF16 tok/s + VRAM at `ctx=4096` for Option D (`micro_batch=1..2`, `activation_checkpointing`) and finalize MTP / prelude latent alignment (`EmbeddingGemma 2`).

---

## 5. Execution Roadmap & Release Gate

| Stage | Deliverable | Status |
| --- | --- | :---: |
| **Stage 3.0** | **Post-`2.5` Calibration, `300M` Loop Probes (`Arms 7–9`), & Hardware Benchmark:** Stage 2.5 (`EXPERIMENTS.md §5.10`), `Arm 7` `nested_gru` (`§5.11`), and `Arms 8–9` iso-FLOP loop-allocation (`§5.12`: **`4+[4×2]+8` won at `0.9089` BPB**) are complete; next benchmark **Option D (`201M`, `4+[4×2]+8`)** at `ctx=4096` and lock MTP/latent alignment. | **IN PROGRESS** |
| **Stage 3.1** | **`wiki-en` Shard Tokenization & Semantic Stream Build:** Tokenize clean `wikimedia/wikipedia` (`20231101.en`) into `16k`-BPE `.bin` shards; build `ctx=4096` Stage 3.A semantic+procedural memmap stream + refined `v3_semantic` Stage 3.B dataset (`0` unverified citations/calcs). | **PENDING** |
| **Stage 3.2** | **Stage 3.A Plateau (`12.0B` tok) + Stage 3.B Cooldown (`+1.5B` tok):** Train `pyrenoia_179m_en_v3` (or `156m`) end-to-end with live monitor tracking (`BPB`, `loop_cos`, `loop_gate`, `wRMS`, `actRMS`). | **PENDING** |
| **Stage 3.3** | **Full Benchmark Audit & Optional Stage 3.C RLVR:** Run `eval_real_research.py` (`209k` Simple Wiki + optional `500k` Full Wiki leads), `Gate 2`, `pyrenoia-DSL`, `OOD`, and interactive `pyrenoia chat`; clear all Stage 2.6 / `v1.0.0` release thresholds (`≥70%` Wiki 1-hop, `≥50%` Wiki multihop+`calc`, `≥75%` word math, `≥75%` anti-fantasy, `≥75%` conceptual chat, `≥98%` Gate 2 & DSL). | **GATE** |
