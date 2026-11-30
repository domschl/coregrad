# coregrad

A compact, tokenizer-free, open-data **multilingual cognitive core** LLM (`coregrad-Byte`) built and trained from scratch in clean PyTorch on a single consumer GPU (RTX 4070 Ti, 12 GB VRAM).

`coregrad` combines the minimal, readable engineering ethos of `micrograd` / `nanoGPT` with the cognitive-core thesis: dedicate a tiny **74.7M-parameter** model (`99.7%` active non-embedding compute) to **multi-script language, reasoning, `coregrad-DSL` symbolic/logic offloading, and grounded tool orchestration** across **9 languages / 6 disjoint scripts** (`EN, DE, FR, LA, GRC, AR, SA, BO, ZH`), while outsourcing **world and personal knowledge** to external local retrieval (hybrid `google/embeddinggemma-2` + SQLite FTS5 BM25).

## Flagship `coregrad-75m-byte v1.0` Snapshot (`9.66 GB` UTF-8, `100%` Open Data)
- **Architecture:** Raw UTF-8 (`V=288`: 256 bytes + 32 protocol slots) → residual-init causal `Conv1d(k=4)` → `2×` local `FlexAttention` encoder (`W=256`) → **Entropy-Adaptive H-Net Cosine Router** (`target_bits=5.8`) → **`4×3` Shared Outer-GRU Global Core** (`d=896, 14Q/7KV`, 16 effective layers) → parallel $O(\log M)$ EMA + STE upsampler → `2×` local decoder → tied `288`-way head (`L=8,192 B` native).
- **12-Domain Multi-Script BPB (`L=8,192 B`):** **`1.0177`** mean (`bo 0.495`, `code 0.545`, `sa 0.674`, `cosmo 0.762`, `grc 0.812`, `finemath 0.927`, `ar 1.027`, `fr 1.114`, `en 1.173`, `de 1.346`, `la 1.457`, `zh 1.879`) with record-low `24%` greedy 4-gram repetition.
- **Locked Benchmarks:** **Perfect `100.0%` Gate 2** across all 5 metrics (`372/372` tool syntax, `100/100` calc, `90/90` grounded retrieval, `100%` cite with `0` hallucinations, `30/30` abstention), **`95.6%` (`153/160`) `coregrad-DSL`** (`100%` bindings/pipelines/SymPy, `82.5%` unseen-vocab `prove()` logic), **`100%` OOD chat**, **`12.0%` GSM8K (`100%` syntax)**, **`28.0%` SQuAD v2 EM**, **`52.0%` SQuAD v2 unanswerable abstention**, and **`46.0%` (`1h`) SQuAD v2 target citation**.

## Documentation & Study Template
- **[Architecture Blueprint & Custom-Language Guide](docs/ARCHITECTURE.md):** Complete diagram of `CoreGradByteLM`, layer-by-layer links to code/study-guide/ablations, reproducible Stage 0→2 recipe, and step-by-step *"Bring Your Own Languages"* guide.
- **[Study Guide](docs/STUDY_GUIDE.md):** Chapter-by-chapter technical walkthrough (Chapters 1–10) mapped directly to `src/coregrad/`.
- **[Research Experiments](docs/EXPERIMENTS.md):** Full empirical monograph covering Latent Memory Bridge & GQA KV-Bank (§1), 6-model Dense vs. Looped Pareto Ladder (§2.1–2.2), Outer-GRU & Muon OU Scaling Law (§2.3), `coregrad-DSL` (§3), Interleaved WSD (§4), and `coregrad-Byte` H-Net + Multilingual Scaling Law + `75M` Flagship (§5.1–5.6).
- **[`coregrad-DSL` Language Reference](docs/DSL_REFERENCE.md):** Complete syntax, `let` bindings, `|>` pipelines, bounded recursion, SymPy symbolic bridge, `prove(...)` logic engine, and sandbox limits.
- **[Local Research Guide](docs/LOCAL_RESEARCH_GUIDE.md):** How to index and query your own multilingual Markdown libraries with hybrid `EmbeddingGemma 2` + SQLite FTS5 BM25.
- **[Datasets & Licenses](docs/DATASETS.md):** Exact Hugging Face repos, pinned revisions, licenses, mixture weights, and token/dedup counts (100% open data).
- **[Prior Research & References](docs/REFERENCES.md):** Full bibliography linking papers directly to code modules.
- **[Project Plan](plan/project_plan.md):** Completed Gates 1–4 + user-centric Stage 3 roadmap.

## Quickstart (`coregrad-Byte` Flagship Workflow)

```bash
# 1. Provision environment (Python 3.13/3.14 + PyTorch CUDA 13.4)
uv sync --extra dev
# Optional: add retrieval extras for EmbeddingGemma 2
uv sync --extra dev --extra retrieval

# 2. Configure local dataset cache (gitignored)
cp configs/sources.example.yaml configs/sources.local.yaml
# Edit configs/sources.local.yaml or export COREGRAD_HF_CACHE=/path/to/hf-cache

# 3. Verify repo hygiene and unit tests
uv run python scripts/check_hygiene.py
uv run pytest

# 4. Launch live training monitor (byte-mode KPIs, 0-shot overlays, experiment groups)
uv run python scripts/monitor.py --port 8765

# 5. Prepare 100% public 12-domain UTF-8 shards & localized Stage 2 SFT data
uv run python scripts/prepare_multilingual_byte_shards.py --out-dir data/multilingual_stage1
uv run python scripts/prepare_multilingual_sft.py --out-dir data/phase5_byte/sft_polish --randomize-doc-ids --polish-upsample

# 6. Train flagship coregrad-75m-byte (Stage 1 plateau -> Stage 2 8KB interleaved decay -> 30m polish)
#    See docs/ARCHITECTURE.md §3–§4 for full commands and custom language sets!
TRITON_DEFAULT_FP_FUSION=1 uv run python scripts/train_byte.py \
  --model-config configs/model_75m_hnet_v2_conv.yaml \
  --run-name coregrad_75m_byte_9lang_p4gb \
  --shards-dir data/multilingual_stage1 \
  --mixture "en=0.14,code=0.15,finemath=0.10,cosmo=0.10,de=0.07,fr=0.07,bo=0.07,la=0.06,grc=0.06,ar=0.06,sa=0.06,zh=0.06" \
  --seq-len 4096 --micro-batch 2 --grad-accum 64 --total-bytes 8000000000 \
  --decay-fraction 0.0 --target-bits-per-chunk 5.8 --compile-blocks --multilingual-probes

# 7. Evaluate & query a local Markdown library with EmbeddingGemma 2 + BM25
uv run python scripts/eval_gate2.py --checkpoint runs/coregrad_75m_byte_9lang_stage2_polish/latest.pt
uv run python scripts/eval_dsl.py --checkpoint runs/coregrad_75m_byte_9lang_stage2_polish/latest.pt
uv run python scripts/research_cli.py index ./my_markdown_docs --use-embeddinggemma2
uv run python scripts/research_cli.py chat --checkpoint runs/coregrad_75m_byte_9lang_stage2_polish/latest.pt --index data/index/my_markdown_docs --use-embeddinggemma2
```

*(Historical Phases 1–5.2 English `16k` BPE scripts — `scripts/train.py`, `scripts/train_sft.py`, `scripts/train_grpo.py`, `configs/model_125m.yaml`, `configs/model_32m_looped16_gru.yaml` — remain fully supported and tested as the documented BPE baseline.)*

## Authors & AI Collaboration
- **Project Concept & Direction:** `domschl`
- **Architecture, Implementation & Planning:** Antigravity (Gemini, Google DeepMind) in collaboration with `domschl`

## License
`coregrad` source code, configs, documentation, and trained open-data artifacts are released under the **[MIT License](LICENSE)**. Upstream public training datasets retain their original open licenses as documented in [docs/DATASETS.md](docs/DATASETS.md).
