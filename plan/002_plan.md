# `pyrenoia` Plan 002: English-Only Cognitive Core v2
### Architecture Search, Enriched Combined Reasoning, Staged Interleaving + RLVR, & Open-KB Quality Gate

> *Active project roadmap starting from the Phase 5.4 quality audit. Phases 0–5.4 (tokenization experiments, Outer-GRU discovery, `pyrenoia-DSL`, `pyrenoia-Byte` H-Net, 9-language scaling law, Rich research TUI, and pre-release audit) are archived in [`001_plan.md`](001_plan.md).*

---

## 0. Purpose & Reset Premise

Following the Phase 5.4 live quality audit, public release (`v1.0.0`) was deliberately **held** because real interactive tool phrasing, reading comprehension, and anti-fantasy groundedness did not yet meet release standards. **Plan 002** narrows scope back to **English-only** and treats **non-templated open-encyclopedia RAG performance** — measured live against `209,666` Simple English Wikipedia lead paragraphs (`data/index/simple_wiki_leads`) via [`scripts/eval_real_research.py`](../scripts/eval_real_research.py) — as the sole release gate before ever re-expanding to multiple languages or H-Net byte patching.

---

## 1. Key Lessons Learned From `001_plan.md`

### What Worked & Is Retained
1. **Outer-GRU Looped Depth-RNN (`2 + 4×3 + 2`) + Fixed Muon:** Eliminated weight/activation explosion (`wRMS_eq ≈ 0.190 * sqrt(muon_lr / wd)`, locked at `muon_lr = 0.015, weight_decay = 0.05`) and beat `125M` dense at **¼ the parameters** (`33M` Outer-GRU `3.5B`: **`56.0%`** vs `26.0%` OOD SQuAD EM, **`25.0%`** vs `8.3%` live Simple Wikipedia 1-hop, **`98.1%`** vs `95.0%` `pyrenoia-DSL`, **`0.8572` BPB / `96.9%` grammar**).
2. **Interleaved WSD Annealing (`−0.1266 BPB` less forgetting):** Blending assistant-masked tool/reasoning trajectories into the WSD cosine decay phase beat traditional pretrain → sequential SFT across base BPB retention, Gate 2, and `pyrenoia-DSL`.
3. **Hybrid Retrieval Stack (`EmbeddingGemma 2` + SQLite FTS5 BM25 via RRF):** Text-only compiled BF16 `EmbeddingGemma 2` (`256d` MRL, `~390–410 chunks/s`) + FTS5 already achieves **`90.0%` (`18/20`) live `R@3` retrieval** over `209,666` real Wikipedia articles once clean queries are issued.
4. **Realistic Non-Templated Verification ([`scripts/eval_real_research.py`](../scripts/eval_real_research.py)):** Synthetic benchmarks (`100%` Gate 2, `95.6%` DSL) masked real-world failure modes; the 40-task Simple Wikipedia benchmark immediately exposed query corruption, citation clipping, and ungrounded fabrication.

### What Failed & Is Corrected Here
1. **Premature 9-Language Dilution & Missing Byte-Core Global Glue:** Splitting `75M` params / `9.82 GB` across 12 domains / 6 scripts left English with only **`~1.2 GB` (`~300M` BPE-eq tokens)** (`10×–20×` less than English-only runs), while `PyrenoiaByteLM` passed `256`-byte local windows straight into the shared Outer-GRU loop without full-context chunk prelude/coda Transformer layers.
2. **SFT Data Poisoning (Fixed Across Every Model):** Prepending hidden SQuAD article titles in `_build_search_query` and leaking computed numeric results into `<|think|>` before `calc(...)` in `convert_gsm8k_row` corrupted tool phrasing and multi-step calculation on `125M`, `32M`, and `75M` alike. Fixing both bugs lifted search query cleanliness **`55–58% → 100.0%`**, raised live Wikipedia `R@3` to **`90.0%`**, and cut hallucinated citations **`22–30 → 0`**.
3. **Rigid 1-Template Synthetic Data:** Single-template generators trained the model as a brittle keyword trigger rather than a general English-to-tool translator.
4. **Remaining Comprehension & Anti-Fantasy Ceiling:** Even after fixing SFT queries, `33M / 3.5B / ctx=2048` scored `25%` on live Wikipedia 1-hop, `0%` on Wikipedia read-then-`calc`, and `25%` on hard unanswerable traps — proving the need for **stronger semantic prelude/coda architecture, non-repetitive enriched reasoning data, a scaled English-only base, and final RLVR**.

---

## 2. Core Design & Architectural Decisions

1. **English-Only First (`16k` BPE Throughput Advantage):**
   - Use our `16k` BPE tokenizer (`~4×` sequence compression over UTF-8 bytes) while targeting English only — yielding **`~2.5–3×` higher effective token throughput per GPU-hour** on `1×` RTX 4070 Ti with zero cross-script capacity tax.
   - Revisit tokenizer-free H-Net (`2 byte + [n_1 + loop + n_2] + 2 byte`) and multilingual expansion **only after** English-only clears the Stage 2.6 open-KB release gate.

2. **`n_1 + [loop] + n_2` Architecture Search:**
   - The `4×3` Outer-GRU loop already handles symbolic/multi-step reasoning well; the bottleneck is the semantic "glue" mapping human language into latent reasoning space (`n_1` full-context prelude layers) and back into fluent, faithful grounded prose (`n_2` full-context coda layers).
   - Run a controlled **`300M`-token sweep** (`seed=1337`, `muon_lr=0.015, wd=0.05`, `ctx=2048`) comparing:
     - **Iso-parameter asymmetry triad (`38.94M`, `18` eff layers):** `4 + [4×3] + 2` (encoder-heavy) vs. `3 + [4×3] + 3` (balanced) vs. `2 + [4×3] + 4` (decoder-heavy).
     - **Interface depth vs. width (`d=512 → 640`):** `4 + [4×3] + 4` (`d=512`, `44.84M`, `20` eff layers) vs. `2 + [4×3] + 2` (`d=640`, `47.53M`, `16` eff layers) vs. **Arm 6 (`d=640/1664`, `4 + [4×3] + 4`, `65.23M`, `20` eff layers)**.
   - Monitor `loop_cos` and `loop_gate_mean` on every arm to verify larger `(n_1, n_2)` interfaces do not induce a lazy loop (and rely on early Stage A procedural reasoning mixing to keep gradient pressure on the recurrent core).

3. **Enriched Reasoning & Grounded RAG Curriculum (Tier 1 + Tier 2):**
   - Built in `data/phase5_en_rag_v2/sft/` (**`161,947` train / `2,000` val**, **`113,307 / 113,307` citations verified, `0` mismatches**) via [`scripts/prepare_en_rag_sft.py`](../scripts/prepare_en_rag_sft.py):
     - **Tier 1 (Diverse Human Open Corpora):**
       - `ucinlp/drop` (`24,000`, `CC-BY-SA-4.0`): human Wikipedia reading + verified `search` → `calc` / span synthesis.
       - `hotpotqa/hotpot_qa` (`28,000`, `CC-BY-SA-4.0`): BM25-verified multi-hop Wikipedia leads with **concise 1-line `<|think|>`** (preventing `<|cite|>` truncation) and varied response styles.
       - `rajpurkar/squad_v2` (`24,000`): self-contained questions only, zero hidden-title query leakage, full supporting sentences.
       - `rag-hard-abstain` (`10,000`): **entity-matched anti-fantasy traps** where the real Wikipedia article for `{title}` *is* returned in top-3 `<|result|>`, yet the asked attribute is verified absent → explicit abstain instead of copying unrelated facts.
       - Clean `openai/gsm8k` (`2 × 6,925`, zero pre-calc leaks) + `ChilleD/SVAMP` (`3 × 699`, `MIT`) + `doc_calc` & casual word math (`14,000`) + conflict-filtered `smol-smoltalk` (`12,000`).
     - **Tier 2 (`varied=True` Procedural Generators):** High-variation registers, irrelevant distractor numbers, diverse logic quantifiers (`All`/`If`/`None`), diverse `doc_id` formats, and varied archive/bio/catalog passage styles across [`calc_gen.py`](../src/pyrenoia/synthetic/calc_gen.py), [`dsl_gen.py`](../src/pyrenoia/synthetic/dsl_gen.py), and [`retrieval_gen.py`](../src/pyrenoia/synthetic/retrieval_gen.py).
     - **Tier 3 (Optional Future Add-On):** Verifier-gated local open-LLM paraphrasing if scale-up still needs broader phrasing coverage.

4. **Epoch-Safe Staged Combined Training + Final RLVR:**
   Repeating fixed SFT rows 40+ times during base pretraining causes memorization and wastes masked-token FLOPs. Instead, split reasoning injection cleanly across **three stages**:
   - **Stage A — WSD Plateau (`0 → 85%`, e.g. `8.5B–10B` tokens) | `93.75%` Corpus + `6.25%` Procedural Reasoning:**
     - Use existing `interleave_sft_ratio: 0.0625` (`1/16` microbatches) during plateau pretraining over clean English (`edu-en`, `cosmo`, `code-starcoder`, `finemath`).
     - Feed that `6.25%` slot (`~550–625M` tokens) from a large **`~300M+`-token, mostly unique-seed `varied=True` procedural reasoning stream** (~80% fresh procedural `calc`/`dsl`/`logic`/`retrieval`/`doc_calc` + ~20% `1×` human QA/math) so every example sees **`≤ 2` total epochs** (`< 2%` masked-FLOP cost), seeding tool/reading representations natively while keeping the archived base plateau un-overfit and reusable.
   - **Stage B — Stronger Interleaved WSD Decay (`85% → 100%`, `~1.0B` tokens) | `70–75%` Replay + `25–30%` Enriched SFT:**
     - Branch from the archived plateau (`decay_only`, cosine cooldown) blending `70–75%` English base replay with `25–30%` `data/phase5_en_rag_v2/sft/` (`~250–300M` SFT tokens = **`~3–3.5` total epochs**, avoiding heavy overfitting) to sharpen fluency, full-sentence citation synthesis, and zero forgetting.
   - **Stage C — Final GRPO / RLVR Polish:**
     - Run verifiable online rollouts ([`scripts/train_grpo.py`](../scripts/train_grpo.py) / [`src/pyrenoia/train/grpo.py`](../src/pyrenoia/train/grpo.py)) rewarding query cleanliness, exact `calc`/`pyrenoia-DSL`, valid citations, and **strict anti-fantasy abstention** directly on real Wikipedia + entity-matched distractor pools.

---

## 3. Execution Roadmap & Hard Quality Gate

| Stage | Scope & Concrete Deliverable | Status |
| --- | --- | :---: |
| **Stage 2.1** | **6-Arm `n_1 + [4×3] + n_2` Architecture Search (`300M` tok/arm):** Completed in [`EXPERIMENTS.md §5.7`](../docs/EXPERIMENTS.md). At iso-`38.94M`, coda-heavy `2+[4×3]+4` (`0.9388`) beat `3+[4×3]+3` (`0.9424`) and `4+[4×3]+2` (`0.9460`); **Arm 6 (`d=640/1664`, `4+[4×3]+4`, `65.23M`)** combined width with deeper prelude+coda to sweep every metric: **`0.9130` BPB** (`−0.0125` vs. Arm 5), steepest `900→2288` slope (`−0.1618`), lowest `rep4(T0.7)=9%`, active loop (`loop_cos=0.882, gate=0.71`), and `58.0k tok/s` (`5.87 GB` VRAM). | **COMPLETED** |
| **Stage 2.2** | **Tier 1+2 Enriched SFT (`phase5_en_rag_v2`) + Plateau Stream Generator:** Tier 1+2 SFT built (`161,947` train, `0` cite mismatches). Built Stage A unique-seed plateau reasoning memmap stream via [`prepare_plateau_reasoning_stream.py`](../scripts/prepare_plateau_reasoning_stream.py): `732,624` examples (`87.4%` fresh procedural / `12.6%` `1×` human) → **`88,742` packed `4096`-tok rows (`363.49M` total / `85.60M` trainable tokens, `459,512` cites audited, `0` mismatches)**. | **COMPLETED** |
| **Stage 2.3** | **English Scale-Up (`65M d=640 4+[4×3]+4`, `ctx=4096`):** Completed [`EXPERIMENTS.md §5.8`](../docs/EXPERIMENTS.md) (`8.5B` Stage A `47.0h` → `0.8690` best BPB; `+1.0B` Stage B `5.56h` → **`0.7753` all-time best BPB**, `96.9%` grammar, `66.7%` 4-way, `loop_cos=0.530`). Eval hit **`100.0%` `pyrenoia-DSL` (`160/160`)**, **`60.0%` SQuAD EM**, **`16.0%` GSM8K**, **`95.0%` live Wiki `R@3`**, **`100.0%` anti-fantasy (`8/8`)**, and **`58.3%` Wiki 1-hop (`+33.3pp`)**; exposed post-retrieval `calc()` & over-abstention policy gap (`0/8` multihop+calc, `50%` Gate 2 retrieval). | **COMPLETED** |
| **Stage 2.4** | **GRPO / RLVR Diagnostic & Forensic Audit:** Upgraded [`grpo.py`](../src/pyrenoia/train/grpo.py) with symmetric rewards + `DROP+calc`/`HotpotQA`/`hard_abstain` envs (`grpo_v2`: Gate 2 retrieval `50.0% → 58.9%` `0h`, `word_math` `37.5% → 50.0%`, `100%` abstention, but `R@3` `95% → 85%` & syntax `97.9%`; logged in [`EXPERIMENTS.md §5.9`](../docs/EXPERIMENTS.md)). Forensic trace review confirmed polish/RLVR cannot fix root SFT template shortcuts + `65M` capacity saturation. | **COMPLETED** |
| **Stage 2.5** | **Fast SFT Isolation Test (`v3_semantic` on `65M Stage A`, `1.0B` tok):** Completed [`EXPERIMENTS.md §5.10`](../docs/EXPERIMENTS.md). Built `21,497` verifier-gated `Qwen2.5-7B` teacher trajectories (`0` bad cites across `40,494`, `81,578` SFT mix) and annealed `+1.0B` tok from `Stage A` (`0.7764` BPB). **Breakthrough:** `wiki_multihop_calc` jumped **`0.0% → 75.0%` (`6/8`)**, valid Wiki cites `80% → 95%`, SQuAD cite `70% → 94%`, Gate 2 retrieval `50% → 60%`. **Exposed mix + capacity limits:** `search→calc` over-triggering (`abstain` `25%`, `1-hop` `41.7%`), `bindings` `0%`, `direct_chat` `0/4` (`c_stack_queue` still hallucinated). Gate passed cleanly into [`003_plan.md`](003_plan.md). | **COMPLETED** |
| **Stage 2.6** | **Open-KB Release Quality Gate & `003_plan.md` Handoff:** Evaluate Stage 2.5 against the mandatory thresholds below; fold empirical lessons into [`003_plan.md`](003_plan.md) (English Wikipedia pretrain mix + `~155M–190M` scaled Outer-GRU core + semantic Stage A/B curriculum) if `65M` capacity remains below release bar. | **GATE** |

### Stage 2.6 Mandatory Release Thresholds ([`scripts/eval_real_research.py`](../scripts/eval_real_research.py) + Interactive Verification)
- **Tool Syntax Validity:** `≥ 98.0%`
- **Search Query Cleanliness:** `≥ 95.0%` *(zero hallucinated title prefixes)*
- **Live Wikipedia `R@3` Hit Rate (`209k` KB):** `≥ 85.0%`
- **Wiki 1-Hop Grounded Accuracy *(fact + valid cite)*:** **`≥ 70.0%`** *(baseline was `25.0%`)*
- **Wiki Multi-Hop + `calc` Accuracy:** **`≥ 50.0%`** *(baseline was `0.0%`)*
- **Wiki Valid Citation Rate & Hallucinations:** `≥ 90.0%` valid / **`≤ 1` hallucinated**
- **Everyday Word Math (`calc`) Accuracy:** **`≥ 75.0%`** *(baseline was `37.5%`)*
- **Anti-Fantasy Abstention Accuracy:** **`≥ 75.0%`** *(baseline was `25.0%`)*
- **Direct Conceptual Chat Accuracy:** **`≥ 75.0%`** *(fluent, accurate, non-repetitive)*
- **Locked Regression Suites:** Gate 2 `≥ 98%` across all 5 metrics, `pyrenoia-DSL ≥ 95%`, plus live manual pass in `uv run pyrenoia chat`.

---

## 4. Risks & Guardrails

| Risk | Mitigation |
| --- | --- |
| **SFT memorization during combined plateau training** | Strict `≤ 6.25%` plateau share fed mostly by unique-seed procedural tasks (`≤ 2` epochs total) + `25–30%` decay share (`~3` epochs). |
| **Lazy Outer-GRU loop when `n_1 + n_2` grows** | Track `loop_cos` and `loop_gate_mean` in Stage 2.1; reject any topology where `loop_cos > 0.90` at convergence. |
| **12 GB VRAM OOM at `ctx=4096` (`~100M–140M` model)** | Use `micro_batch` tuning + `activation_checkpointing` when scaling to `ctx=4096` in Stage 2.3. |
| **Premature scope expansion** | Keep `v1.0.0` strictly English-only until the open-KB quality gate (Stage 2.6 here or [`003_plan.md`](003_plan.md)) passes live and locked thresholds; defer H-Net byte / multi-language work until after `v1.0.0`. |
| **Git hygiene** | Never write private paths or tokens into tracked files; run `check_hygiene.py`, `ruff`, and `pytest` on every code/doc change. |

---

## 5. Stage 2.5 Fast Isolation Test (Diagnostic Gate for [`003_plan.md`](003_plan.md))

### 5.1 Why Polish / RLVR Alone Could Not Clear the Gate
Post-Stage-B/C trace forensics across `runs/eval/real_research_65m_en_v2_stageB.json` and [`public_tools.py`](../src/pyrenoia/synthetic/public_tools.py) isolated **two distinct classes of root causes**:
1. **Self-Inflicted SFT Shortcut Biases (`phase5_en_rag_v2/sft/`):**
   - **Regex Stopword-Stripped Queries (`_build_search_query`):** Truncating to the first 7 non-stopwords dropped trailing entities on multi-entity questions (e.g., chopping `"Apollo 11"` off `w2_ww2_apollo`) and, via `DROP`, taught the model to route self-contained numeric problems (`m_train_speed`, `m_area_diff`, `m_carnot_direct`) into `search(...)` and then abstain.
   - **Placeholder `<|think|>` + Single-Span Extractive Copy-Paste (`iter_squad_v2` / `iter_hotpotqa`):** Training on `"Docs X, Y establish that the answer is {ans}"` followed by `"{1 short span} — {verbatim 1st sentence} <|cite|>"` taught the model to answer only the first half of two-part questions (`w1_curie`, `w1_everest`, `w1_einstein`) and to terminate `2-hop` `search → search` chains without ever invoking `calc(...)` even when both dates were already retrieved (`w2_newton_einstein`).
   - **Roleplay-Heavy Chat Mix (`smol-smoltalk`):** Diluted crisp analytical/conceptual definitions (`c_stack_queue`).
2. **Model Scale & Pretraining World-Knowledge Ceiling (`65M` / `54.7M` Non-Emb + `0%` Pretrain Wikipedia):**
   - Stage A saturated around `5.6B–8.5B` tokens (`0.8711 → 0.8700` BPB at `146 tok/param`), while `25%` synthetic `cosmo` dropped to `0.581` BPB vs. `1.023` on `edu-en`.
   - Even with valid tool syntax, `65M` mis-bound `"15% of 320"` as `320 * (1/15)` (`m_percent`), lost the final addition step in `m_discount_tax`, and confused stacks/queues with hierarchical node trees (`c_stack_queue`).

### 5.2 Controlled Isolation Protocol (`~1 Day` Total, Zero Base Re-Pretraining)
Because `runs/pyrenoia_65m_en_v2_stageA_plateau/best.pt` (`8.5B` tokens) was archived **before** Stage B SFT annealing, we can measure the exact contribution of fixing SFT data while holding base weights, token budget, and schedule strictly constant:
1. **Build `data/phase5_en_rag_v3_semantic/sft/` (100% Execution- & Citation-Verified Teacher SFT):**
   - Use a strong local open-weights teacher offline on `1×` RTX 4070 Ti over Simple/English Wikipedia (`simple_wiki_leads`), HotpotQA, DROP, GSM8K/SVAMP, and core STEM/CS conceptual prompts, **strictly gated by deterministic verifiers** (`HybridMarkdownIndex` live hits, `safe_dsl` execution, exact `<|cite|>` `doc_id` + span grounding):
     - **Entity-centric `search()` queries** (`search("World War II")` → `search("Apollo 11")`), replacing `_build_search_query` regex stripping.
     - **Genuine causal `<|think|>` reasoning:** explicitly decomposing multi-part questions, extracting exact figures/facts per `doc_id`, identifying missing bridge entities or calculations, and verifying completeness before answering.
     - **Multi-skill trajectories (`search → [search] → calc → synthesized prose`)** covering 1-hop multi-fact synthesis, 2-hop entity comparison, and 1/2-hop read-then-`calc` over real Wikipedia leads.
     - **Sharp routing contrast pairs:** self-contained math/physics formulas (`calc` directly, never `search`), open-world factual lookup (`search`), entity-matched unanswerable traps (`abstain`), and concise analytical STEM/CS explanations (replacing wizard/persona SmolTalk).
2. **Run `pyrenoia_65m_en_v2_stageB_v3_semantic` (`+1.0B` Tokens, `~5.5h`):**
   - Branch from `runs/pyrenoia_65m_en_v2_stageA_plateau/best.pt` (`--init-optimizer`, cosine WSD decay `8.0e-4 → 8.0e-5`, `75%` English base replay + `25%` `v3_semantic` SFT, `loop_emb` weight decay active).
3. **Evaluate & Calibrate [`003_plan.md`](003_plan.md):**
   - Run all 4 benchmark suites (`eval_real_research.py`, `Gate 2`, `pyrenoia-DSL`, `OOD`) and compare side-by-side against `pyrenoia_65m_en_v2_stageB_decay`:
     - Quantify which failure modes vanish purely from semantic SFT (`query cleanliness`, `wiki_1hop`, `wiki_multihop_calc`, `word_math` routing) vs. which remain bounded by `65M` compositional semantics and missing Wikipedia pretraining.
     - Update [`003_plan.md`](003_plan.md) with any empirically discovered data ratios, trajectory length limits, or architecture tweaks before launching the full `003` run.
