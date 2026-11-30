# Local Research Guide: Integrating Your Own Markdown Libraries

Because `coregrad` is designed as a **cognitive core**, its weights do **not** need to be retrained on your private books, papers, or notes. You can keep the open-data model weights completely unchanged and mount any local folder (or multiple folders) of Markdown files at **inference time**.

---

## 1. Preparing Your Markdown Library

`coregrad`'s indexer recursively scans one or more directories for `*.md` files. Common research workflows include:
- **Ebook & PDF libraries:** Export books/articles (e.g., from Calibre, Zotero, or PDF archives) to clean Markdown via Pandoc, Marker, or OCR pipelines, placing one `.md` file per book or paper.
- **Structured summaries:** If you maintain generated or hand-written English summaries alongside full-text books, you can pass **both** directories to the indexer (`books/ summaries/`).
- **Personal notes & wikis:** Standard Markdown folders (Obsidian, Foam, Logseq, plain notes) work directly; `# H1` headers are used as document titles (falling back to the filename).

---

## 2. Handling Multilingual Libraries

- **Flagship `coregrad-75m-byte v1.0` (Recommended):** Natively supports **9 languages across 6 scripts** (`EN, DE, FR, LA, GRC, AR, SA, BO, ZH`) directly on raw UTF-8 with an **`8,192 B` context window**, pairing seamlessly with `google/embeddinggemma-2` (100+ languages). **Do not** pass `--english-only` when indexing multilingual libraries for `coregrad-75m-byte` — and always enable `--use-embeddinggemma2` for non-spaced scripts (`zh`, `bo`, `sa`) so semantic vectors complement lexical BM25.
- **Want to adapt to a private corpus or a 10th language?** Because `coregrad-Byte` has no fixed BPE vocabulary, you can either query any library immediately via zero-training RAG (default), or run an optional local continual adaptation pass (see [`docs/ARCHITECTURE.md §4`](ARCHITECTURE.md#4-bring-your-own-languages-guide-training-on-a-custom-base-language-set) and Stage 3.3 in [`plan/project_plan.md`](../plan/project_plan.md)).
- **Legacy English-only BPE checkpoints (`coregrad-125m` / `coregrad-32m-gru`):** If using an older English-only `16k` BPE checkpoint on a mixed-language library, pass `--english-only` alongside an English-summaries directory so non-English full texts are filtered out at index time.

---

## 3. Indexing & Embedding Options

First install the optional retrieval dependencies (`transformers`, `sentence-transformers`):

```bash
uv sync --extra dev --extra retrieval
```

### Option A: Hybrid `EmbeddingGemma 2` + SQLite FTS5 BM25 (Recommended)
Combines dense semantic vectors from [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache-2.0, Matryoshka truncation to `256d` or `768d`) with SQLite FTS5 BM25 (`porter unicode61` stemming + stopword filtering), fused via Reciprocal Rank Fusion (RRF):

```bash
uv run python scripts/research_cli.py index /path/to/markdown_dir \
  --out data/index/my_library \
  --use-embeddinggemma2 \
  --mrl-dim 256 \
  --chunk-chars 1000
```

- **Why `--chunk-chars 1000`?** Compact ~250-token chunks mean `search(query, k=3)` uses ~750 tokens, fitting comfortably inside a 2,048-token context window alongside `<|think|>` traces and follow-up `read()` / `calc()` calls.
- **Why `--mrl-dim 256`?** Matryoshka truncation cuts vector storage and dot-product latency by 3× vs. 768d with minimal retrieval quality loss.

### Option B: Zero-Download BM25-Only Mode
If you want instant indexing with zero embedding model downloads (or no GPU memory used by the embedder), omit `--use-embeddinggemma2`:

```bash
uv run python scripts/research_cli.py index /path/to/markdown_dir --out data/index/my_library
```

---

## 4. Querying Your Library

### Interactive Research Session
```bash
uv run python scripts/research_cli.py chat \
  --checkpoint runs/coregrad_75m_byte_9lang_stage2_polish/latest.pt \
  --index data/index/my_library \
  --use-embeddinggemma2 --mrl-dim 256
```

### Single Non-Interactive Query
```bash
uv run python scripts/research_cli.py chat \
  --checkpoint runs/coregrad_75m_byte_9lang_stage2_polish/latest.pt \
  --index data/index/my_library \
  --use-embeddinggemma2 --mrl-dim 256 \
  --ask "What are the main causes discussed across the indexed articles?"
```

---

## 5. Reproducible Public Demo (Try It Without Private Data)

To verify the full hybrid indexing + CLI pipeline strictly on open-licensed data:

```bash
# 1. Export 35 held-out public Wikipedia articles from SQuAD v2 validation as Markdown
uv run python scripts/build_public_demo_library.py

# 2. Index with EmbeddingGemma 2 + SQLite FTS5 BM25
uv run python scripts/research_cli.py index data/demo_library \
  --out data/index/demo_hybrid --use-embeddinggemma2 --mrl-dim 256

# 3. Query interactively or via --ask
uv run python scripts/research_cli.py chat \
  --checkpoint runs/coregrad_75m_byte_9lang_stage2_polish/latest.pt \
  --index data/index/demo_hybrid --use-embeddinggemma2 --mrl-dim 256
```

---

## 6. Bridging an External Pre-Built Vector Database

If you already maintain an external vector database or personal wiki engine (for example, a system indexing long 3,000-character book chunks), you do **not** need to duplicate your index. Implement `coregrad`'s 3-method [`Retriever`](../src/coregrad/tools/retriever.py) protocol (`search`, `read`, `list_docs`) and use `extract_peak_excerpt(chunk_text, query, max_chars=900)` to trim long external chunks around the highest-relevance span before returning them to `coregrad`'s 2,048-token context window.

---

## 7. Privacy Guarantee

- All indexes under `data/index/` and local configs (`configs/sources.local.yaml`) are **gitignored** and verified by `scripts/check_hygiene.py`.
- Pointing `research_cli.py` at private Markdown folders never modifies model weights, keeping your `coregrad` checkpoints 100% open and shareable.
