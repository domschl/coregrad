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
   - Revisit tokenizer-free H-Net (`2 byte + [n_1 + loop + n_2] + 2 byte`) and multilingual expansion **only after** English-only clears the Stage 2.5 open-KB release gate.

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
| **Stage 2.4** | **GRPO / RLVR Anti-Fantasy, Multi-Hop & Doc-Then-`calc` Polish:** Upgraded [`grpo.py`](../src/pyrenoia/train/grpo.py) with symmetric rewards + `DROP+calc`/`HotpotQA`/`hard_abstain` envs (`grpo_v2`: Gate 2 retrieval `50.0% → 58.9%` `0h`, `word_math` `37.5% → 50.0%`, `100%` abstention, but `R@3` `95% → 85%` & syntax `97.9%`). Next: targeted Wikipedia `search -> calc` + `word_math` replay polish from `Stage B/best.pt` before final RLVR. | **IN PROGRESS** |
| **Stage 2.5** | **Open-KB Release Quality Gate:** Pass every threshold below on `simple_wiki_leads` (`209,666` articles) and live interactive `pyrenoia chat` (plus optional `20231101.en` top-`500k` Wikipedia leads check) before preparing PyPI / GitHub / HF `v1.0.0`. | **GATE** |

### Stage 2.5 Mandatory Release Thresholds ([`scripts/eval_real_research.py`](../scripts/eval_real_research.py) + Interactive Verification)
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
| **Premature scope expansion** | Keep `v1.0.0` strictly English-only until Stage 2.5 passes live and locked thresholds; only then re-introduce H-Net byte / multi-language work under a future `003_plan.md`. |
| **Git hygiene** | Never write private paths or tokens into tracked files; run `check_hygiene.py`, `ruff`, and `pytest` on every code/doc change. |
