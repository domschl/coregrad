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

### Option A: Hybrid `EmbeddingGemma 2` + Script-Aware SQLite FTS5 BM25 (Recommended)
Combines dense semantic vectors from [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (Apache-2.0, 100+ languages, Matryoshka truncation to `256d` or `768d`) with **script-aware SQLite FTS5 BM25** (Unicode diacritic folding for German/French/Greek/Arabic/Sanskrit, *tsheg*-syllable & bigram tokenization for Tibetan, and character bigram/unigram tokenization for Chinese/Japanese), fused via Reciprocal Rank Fusion (RRF):

```bash
uv run python scripts/research_cli.py index /path/to/markdown_dir \
  --out data/index/my_library \
  --use-embeddinggemma2 \
  --mrl-dim 256 \
  --chunk-chars 1000
```

- **Auto-detection:** Indexing writes `meta.json` alongside `index.sqlite` and `embeddings.npy`, so `research_cli.py chat --index data/index/my_library` automatically attaches `EmbeddingGemma 2` at the matching `mrl_dim` unless you pass `--bm25-only`.
- **Why `--chunk-chars 1000`?** Compact passages let `search(query, k=3)` fit cleanly inside `coregrad-75m-byte`'s `8,192 B` context window alongside `<|think|>` traces and follow-up `read()` / `calc()` calls.
- **Why `--mrl-dim 256`?** Matryoshka truncation cuts vector storage and dot-product latency by 3× vs. 768d with minimal retrieval quality loss.

### Option B: Zero-Download Script-Aware BM25 Mode
If you want instant indexing with zero embedding model downloads (or no GPU memory used by the embedder), omit `--use-embeddinggemma2` (all 9 flagship scripts still match cleanly via script-aware FTS5 BM25):

```bash
uv run python scripts/research_cli.py index /path/to/markdown_dir --out data/index/my_library
```

---

## 4. Querying Your Library

If you omit `--checkpoint`, `research_cli.py chat` automatically loads the local flagship checkpoint (`runs/coregrad_75m_byte_9lang_stage2_polish/latest.pt` if present).

### Interactive Research Session
```bash
uv run python scripts/research_cli.py chat --index data/index/my_library
```

Interactive commands inside the session:
- `/docs [filter]` — list indexed documents (`doc_id` and title)
- `/search <query>` — test hybrid `EmbeddingGemma 2` + script-aware BM25 search directly
- `/sources` — inspect full retrieved/cited passages from the last answer
- `/trace` — toggle showing `<|call|>` tool invocations
- `/calc <expr>` — run any `coregrad-DSL` expression directly in the sandbox (arithmetic, pipelines, SymPy, `prove(...)`)
- `/examples` — show ready-to-paste multilingual sample queries
- `/help`, `/quit` (`exit`, `:q`)

### Single Non-Interactive Query
```bash
uv run python scripts/research_cli.py chat \
  --index data/index/my_library \
  --show-sources \
  --ask "What are the main causes discussed across the indexed articles?"
```

---

## 5. One-Command Multilingual Public Demo (Try It Without Private Data)

Launch a self-contained **9-language / 6-script public-domain demo library** (`EN, DE, FR, LA, GRC, AR, SA, BO, ZH` — zero Hugging Face dataset cache needed) indexed automatically with `EmbeddingGemma 2` + script-aware BM25:

```bash
# Interactive 9-language demo session (auto-builds & indexes data/demo_multilingual)
uv run python scripts/research_cli.py chat --demo

# Single query with source snippets (or add --bm25-only to skip EmbeddingGemma 2)
uv run python scripts/research_cli.py chat --demo --show-sources \
  --ask "In what year did Voyager 1 cross the heliopause, and at how many AU?"
```

You can also export the SQuAD v2 English demo articles (`35` articles) via:

```bash
uv run python scripts/build_public_demo_library.py            # SQuAD v2 English articles
uv run python scripts/build_public_demo_library.py --multilingual  # 9-language demo only
```

---

## 6. Bridging an External Pre-Built Vector Database

If you already maintain an external vector database or personal wiki engine (for example, a system indexing long 3,000-character book chunks), you do **not** need to duplicate your index. Implement `coregrad`'s 3-method [`Retriever`](../src/coregrad/tools/retriever.py) protocol (`search`, `read`, `list_docs`) and use `extract_peak_excerpt(chunk_text, query, max_chars=900)` to trim long external chunks around the highest-relevance span before returning them to `coregrad`'s 2,048-token context window.

---

## 7. Privacy Guarantee

- All indexes under `data/index/` and local configs (`configs/sources.local.yaml`) are **gitignored** and verified by `scripts/check_hygiene.py`.
- Pointing `research_cli.py` at private Markdown folders never modifies model weights, keeping your `coregrad` checkpoints 100% open and shareable.
