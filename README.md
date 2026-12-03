<p align="center">
  <img src="docs/assets/pyrenoia_banner.jpg" alt="pyrenoia — reasoning kernel" width="100%"/>
</p>

# pyrenoia

> **`pyrenoia`** *(Greek **πυρήν** [pyren] "stone, pit, kernel" + **διάνοια** [dianoia] "discursive reasoning" — literally **"reasoning kernel"**)*
>
> A compact, tokenizer-free, open-data **multilingual reasoning kernel** LLM built and trained from scratch in clean PyTorch on a single consumer GPU (RTX 4070 Ti, 12 GB VRAM). *(Formerly developed as `coregrad` through Phases 0–5.3.)*

`pyrenoia` combines the minimal, readable engineering ethos of `micrograd` / `nanoGPT` with the cognitive-core thesis: dedicate a tiny **74.7M-parameter** model (`99.7%` active non-embedding compute) to **multi-script language, reasoning, `pyrenoia-DSL` symbolic/logic offloading, and grounded tool orchestration** across **9 languages / 6 disjoint scripts** (`EN, DE, FR, LA, GRC, AR, SA, BO, ZH`), while outsourcing **world and personal knowledge** to external local retrieval (hybrid `google/embeddinggemma-2` + script-aware SQLite FTS5 BM25).

## Flagship `pyrenoia-75m-byte v1.0` Snapshot (`9.82 GB` UTF-8, `100%` Open Data)
- **Architecture:** Raw UTF-8 (`V=288`: 256 bytes + 32 protocol slots) → residual-init causal `Conv1d(k=4)` → `2×` local `FlexAttention` encoder (`W=256`) → **Entropy-Adaptive H-Net Cosine Router** (`target_bits=5.8`) → **`4×3` Shared Outer-GRU Global Core** (`d=896, 14Q/7KV`, 16 effective layers) → parallel $O(\log M)$ EMA + STE upsampler → `2×` local decoder → tied `288`-way head (`L=8,192 B` native).
- **12-Domain Multi-Script BPB (`L=8,192 B`):** **`1.0170`** mean (`bo 0.494`, `code 0.546`, `sa 0.673`, `cosmo 0.762`, `grc 0.812`, `finemath 0.927`, `ar 1.027`, `fr 1.114`, `en 1.172`, `de 1.344`, `la 1.457`, `zh 1.876`) with zero forgetting across all 9 languages / 6 scripts.
- **Locked Benchmarks:** **Perfect `100.0%` Gate 2** across all 5 metrics (`372/372` tool syntax, `100/100` calc, `90/90` grounded retrieval, `100%` cite with `0` hallucinations, `30/30` abstention), **`95.6%` (`153/160`) `pyrenoia-DSL`** (`100%` bindings/pipelines/SymPy, `82.5%` unseen-vocab `prove()` logic), **`100%` OOD chat**, **`32.0%` SQuAD v2 span EM**, **`48.0%` (`1h`) SQuAD v2 target citation**, **`42.0%` SQuAD v2 abstention**, **`10.0%` GSM8K (`100%` syntax)**, and **`7/7` (`100%`)** live casual arithmetic/DSL/multilingual/RAG tool routing.

## Documentation & Study Template
- **[Architecture Blueprint & Custom-Language Guide](docs/ARCHITECTURE.md):** Publication-grade SVG diagram of `PyrenoiaByteLM`, layer-by-layer links to code/study-guide/ablations, reproducible Stage 0→2 recipe, and step-by-step *"Bring Your Own Languages"* guide.
- **[Study Guide](docs/STUDY_GUIDE.md):** Chapter-by-chapter technical walkthrough (Chapters 1–10) mapped directly to `src/pyrenoia/`.
- **[Research Experiments](docs/EXPERIMENTS.md):** Full empirical monograph covering Latent Memory Bridge & GQA KV-Bank (§1), 6-model Dense vs. Looped Pareto Ladder (§2.1–2.2), Outer-GRU & Muon OU Scaling Law (§2.3), `pyrenoia-DSL` (§3), Interleaved WSD (§4), and `pyrenoia-Byte` H-Net + Multilingual Scaling Law + `75M` Flagship (§5.1–5.6).
- **[`pyrenoia-DSL` Language Reference](docs/DSL_REFERENCE.md):** Complete syntax, `let` bindings, `|>` pipelines, bounded recursion, SymPy symbolic bridge, `prove(...)` logic engine, and sandbox limits.
- **[Local Research & Private Adaptation Guide](docs/LOCAL_RESEARCH_GUIDE.md):** Index and query multilingual Markdown libraries with Rich TUI (`EmbeddingGemma 2` + script-aware BM25) or run zero-forgetting continual adaptation (`add-corpus → train-corpus → eval-corpus → chat`).
- **[Datasets & Licenses](docs/DATASETS.md):** Exact Hugging Face repos, pinned revisions, licenses, mixture weights, and token/dedup counts (100% open data).
- **[Prior Research & References](docs/REFERENCES.md):** Full bibliography linking papers directly to code modules.
- **[Active Plan 002 (English-Only v2)](plan/002_plan.md) & [Plan 001 Archive](plan/001_plan.md):** Plan 002 (architecture search, enriched combined reasoning + RLVR, and Wikipedia open-KB release gate) and archived Phases 0–5.4.

## Quickstart (`pyrenoia` CLI & Training Workflow)

```bash
# 1. Provision environment (Python 3.13/3.14 + PyTorch CUDA 13.4 + Rich TUI)
uv sync --extra dev --extra retrieval

# 2. Configure local dataset cache (gitignored)
cp configs/sources.example.yaml configs/sources.local.yaml
# Edit configs/sources.local.yaml or export PYRENOIA_HF_CACHE=/path/to/hf-cache

# 3. Verify repo hygiene and unit tests
uv run python scripts/check_hygiene.py
uv run pytest

# 4. Launch the interactive Rich TUI research client on the built-in 9-language demo!
uv run pyrenoia chat --demo

# 5. Or index & query your own multilingual Markdown library (HTML styling stripped automatically)
uv run pyrenoia index ./my_markdown_docs --use-embeddinggemma2
uv run pyrenoia chat --index data/index/my_markdown_docs

# 6. Optional: continually adapt pyrenoia-75m-byte to a private Markdown library (strictly local)
uv run pyrenoia add-corpus ./my_markdown_books --name my_books
uv run pyrenoia train-corpus --name my_books --total-bytes 600000000
uv run pyrenoia eval-corpus --name my_books --checkpoint runs/coregrad_75m_byte_my_books_adapt/latest.pt

# 7. Launch live training monitor (byte-mode KPIs, 0-shot overlays, experiment groups)
uv run python scripts/monitor.py --port 8765
```

*(See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §3–§4 for full Stage 1–2 pretraining commands and custom base-language sets. Historical Phases 1–5.2 English `16k` BPE scripts remain fully supported as the documented baseline.)*

## Authors & AI Collaboration
- **Project Concept & Direction:** `domschl`
- **Architecture, Implementation & Planning:** Antigravity (Gemini, Google DeepMind) in collaboration with `domschl`

## License
`pyrenoia` source code, configs, documentation, and trained open-data artifacts are released under the **[MIT License](LICENSE)**. Upstream public training datasets retain their original open licenses as documented in [docs/DATASETS.md](docs/DATASETS.md).
