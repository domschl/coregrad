"""Decoupled Retriever interface, fast InMemoryBM25Retriever, and Hybrid EmbeddingGemma 2 + SQLite FTS5 index."""

from __future__ import annotations

import contextlib
import json
import math
import re
import sqlite3
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from pyrenoia.data.markdown_clean import clean_markdown_html

# Script-aware Unicode tokenization: Latin/Greek/Arabic/Cyrillic/Indic words + Tibetan syllables + CJK n-grams.
_CJK_RUN_RE = re.compile(r"[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF]+")
_TIBETAN_RUN_RE = re.compile(r"[\u0F00-\u0FFF]+")
_TIBETAN_SPLIT_RE = re.compile(r"[\u0F0B\u0F0C\u0F0D\u0F0E\u0F0F\u0F11\u0F14\s]+")
# Match general Unicode words including combining diacritics / Indic vowel signs (Devanagari, Greek, Arabic, Latin)
_UNICODE_WORD_RE = re.compile(
    r"(?:[^\W\d_\u0F00-\u0FFF\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF]|[\u0300-\u036F\u0591-\u05C7\u064B-\u065F\u0900-\u0963\u0966-\u097F]|[0-9_])+"
)
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
        "for", "from", "had", "has", "have", "he", "her", "his", "how", "i",
        "in", "into", "is", "it", "its", "of", "on", "or", "she", "that",
        "the", "their", "them", "they", "this", "to", "was", "we", "were",
        "what", "when", "where", "which", "who", "why", "with", "you", "your",
    }
)


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source: str = ""


@dataclass(frozen=True)
class SearchHit:
    doc_id: str
    title: str
    start: int
    end: int
    score: float
    text: str

    def to_compact_dict(self) -> dict[str, object]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "span": [self.start, self.end],
            "text": self.text,
        }


class Retriever(Protocol):
    def search(self, query: str, k: int = 3) -> list[SearchHit]: ...

    def read(self, doc_id: str, start: int = 0, length: int = 800) -> dict[str, object]: ...

    def list_docs(self, filter_text: str = "", limit: int = 20) -> list[dict[str, str]]: ...


class Embedder(Protocol):
    dim: int

    def encode_documents(self, texts: list[str]) -> np.ndarray: ...

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...


class EmbeddingGemma2Embedder:
    """Lazy wrapper for google/embeddinggemma-2 (Apache-2.0, text-only, Matryoshka MRL, BF16 on CUDA)."""

    def __init__(
        self,
        model_id: str = "google/embeddinggemma-2",
        mrl_dim: int = 256,
        device: str | None = None,
        batch_size: int = 32,
        max_seq_length: int = 512,
        use_bf16: bool = True,
        compile_model: bool = False,
    ) -> None:
        self.model_id = model_id
        self.dim = mrl_dim
        self._device = device
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.use_bf16 = use_bf16
        self.compile_model = compile_model
        self._model: object | None = None

    def _load(self) -> object:
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            want_cuda = (self._device is None and torch.cuda.is_available()) or (
                isinstance(self._device, str) and self._device.startswith("cuda")
            )
            model_kwargs: dict[str, object] = {}
            if self.use_bf16 and want_cuda:
                model_kwargs["dtype"] = torch.bfloat16
            try:
                self._model = SentenceTransformer(
                    self.model_id,
                    truncate_dim=self.dim,
                    device=self._device,
                    model_kwargs=model_kwargs or None,
                )
            except TypeError:
                if "dtype" in model_kwargs:
                    model_kwargs = {"torch_dtype": model_kwargs["dtype"]}
                self._model = SentenceTransformer(
                    self.model_id,
                    truncate_dim=self.dim,
                    device=self._device,
                    model_kwargs=model_kwargs or None,
                )
            # Free unused multimodal towers for text-only embedding (~70% lower VRAM!) and bound max_seq_length
            with contextlib.suppress(Exception):
                first_mod = self._model[0]  # type: ignore[index]
                inner = getattr(first_mod, "model", None) or getattr(first_mod, "auto_model", None)
                if inner is not None:
                    for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
                        if hasattr(inner, attr) and getattr(inner, attr) is not None:
                            setattr(inner, attr, None)
                    if self.compile_model and want_cuda and hasattr(inner, "language_model"):
                        inner.language_model = torch.compile(inner.language_model, dynamic=True)
            if hasattr(self._model, "max_seq_length"):
                self._model.max_seq_length = self.max_seq_length  # type: ignore[attr-defined]
            if self.use_bf16 and want_cuda and hasattr(self._model, "to"):
                self._model.to(dtype=torch.bfloat16)  # type: ignore[attr-defined]
            if want_cuda:
                torch.cuda.empty_cache()
        return self._model

    def _encode(self, texts: list[str], prompt_name: str | None = None) -> np.ndarray:
        model = self._load()
        kwargs: dict[str, object] = {
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "batch_size": self.batch_size,
            "show_progress_bar": False,
        }
        if prompt_name is not None:
            kwargs["prompt_name"] = prompt_name
        try:
            arr = model.encode(texts, **kwargs)  # type: ignore[attr-defined]
        except (KeyError, ValueError, TypeError):
            kwargs.pop("prompt_name", None)
            arr = model.encode(texts, **kwargs)  # type: ignore[attr-defined]
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        # Ensure MRL truncation + unit L2 normalization
        if arr.shape[1] > self.dim:
            arr = arr[:, : self.dim]
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
        return arr / norms

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, prompt_name="document")

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, prompt_name="query")


def _fold_diacritics(token: str) -> str:
    """Fold Latin/Greek/Arabic diacritics (e.g., polytonic Greek, German umlauts) for tolerant BM25 matching."""
    nfd = unicodedata.normalize("NFD", token)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def _tokenize_bm25(
    text: str,
    drop_stopwords: bool = False,
    *,
    include_folded: bool = False,
) -> list[str]:
    """Script-aware tokenizer supporting spaced Unicode scripts, Tibetan syllables, and CJK n-grams."""
    norm = unicodedata.normalize("NFKC", text)
    toks: list[str] = []

    # 1. Spaced Unicode words (Latin + accents, Greek, Arabic, Devanagari/Sanskrit, Cyrillic, numbers)
    for m in _UNICODE_WORD_RE.finditer(norm):
        w = m.group(0).strip("_").lower()
        if not w:
            continue
        toks.append(w)
        if include_folded:
            folded = _fold_diacritics(w)
            if folded and folded != w:
                toks.append(folded)

    # 2. Tibetan syllables (tsheg/shad-delimited) + adjacent syllable bigrams
    for m in _TIBETAN_RUN_RE.finditer(norm):
        syls = [s for s in _TIBETAN_SPLIT_RE.split(m.group(0)) if s]
        toks.extend(syls)
        toks.extend(syls[i] + syls[i + 1] for i in range(len(syls) - 1))

    # 3. CJK / Han / Kana character bigrams + unigrams (no whitespace in Chinese/Japanese)
    for m in _CJK_RUN_RE.finditer(norm):
        run = m.group(0)
        if len(run) == 1:
            toks.append(run)
        else:
            toks.extend(run[i : i + 2] for i in range(len(run) - 1))
            toks.extend(run)

    if not drop_stopwords:
        return toks
    # Keep single non-ASCII characters (e.g. CJK Hanzi) while dropping 1-char ASCII noise & English stopwords
    filtered = [t for t in toks if t not in _STOPWORDS and (len(t) > 1 or ord(t[0]) > 127)]
    return filtered or toks


def chunk_markdown_text(
    text: str, chunk_chars: int = 1000, overlap_chars: int = 150
) -> list[tuple[int, int, str]]:
    """Split document into compact ~250-token passages preserving exact character offsets across scripts."""
    n = len(text)
    if n == 0:
        return []
    if n <= chunk_chars:
        return [(0, n, text.strip())]

    chunks: list[tuple[int, int, str]] = []
    pos = 0
    while pos < n:
        end = min(n, pos + chunk_chars)
        if end < n:
            search_lo = pos + chunk_chars // 2
            para_break = text.rfind("\n\n", search_lo, end)
            if para_break != -1:
                end = para_break
            else:
                best_sent = -1
                for delim in (". ", "。", "། ", "།", "। ", "।", "؟ ", "\n"):
                    idx = text.rfind(delim, search_lo, end)
                    if idx != -1:
                        best_sent = max(best_sent, idx + len(delim))
                if best_sent != -1:
                    end = best_sent
        snippet = text[pos:end].strip()
        if snippet:
            chunks.append((pos, end, snippet))
        if end >= n:
            break
        pos = max(pos + 1, end - overlap_chars)
    return chunks


def extract_peak_excerpt(text: str, query: str, max_chars: int = 900) -> str:
    """Trim a long external chunk around the highest query-term overlap window."""
    if len(text) <= max_chars:
        return text
    q_terms = set(_tokenize_bm25(query))
    if not q_terms:
        return text[:max_chars]

    step = 150
    best_pos = 0
    best_score = -1
    for start in range(0, max(1, len(text) - max_chars + 1), step):
        window = text[start : start + max_chars]
        w_terms = set(_tokenize_bm25(window))
        score = len(q_terms & w_terms)
        if score > best_score:
            best_score = score
            best_pos = start
    return text[best_pos : best_pos + max_chars].strip()


class InMemoryBM25Retriever:
    """Zero-I/O pure-Python BM25 retriever for synthetic trajectory generation & GRPO."""

    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs: dict[str, Document] = {d.doc_id: d for d in docs}
        self.k1 = k1
        self.b = b
        self._chunks: list[tuple[str, str, int, int, str, Counter[str], int]] = []
        self._df: Counter[str] = Counter()

        for doc in docs:
            for start, end, snippet in chunk_markdown_text(doc.text, chunk_chars=900, overlap_chars=120):
                toks = _tokenize_bm25(f"{doc.title} {snippet}")
                tf = Counter(toks)
                self._chunks.append((doc.doc_id, doc.title, start, end, snippet, tf, len(toks)))
                for term in tf:
                    self._df[term] += 1

        self._n_chunks = max(len(self._chunks), 1)
        self._avgdl = sum(c[6] for c in self._chunks) / self._n_chunks

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        q_terms = _tokenize_bm25(query, drop_stopwords=True)
        if not q_terms or not self._chunks:
            return []

        scored: list[tuple[float, int]] = []
        for idx, (_, _, _, _, _, tf, dl) in enumerate(self._chunks):
            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                df = self._df[term]
                idf = math.log(1.0 + (self._n_chunks - df + 0.5) / (df + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(self._avgdl, 1e-6))
                score += idf * (f * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits: list[SearchHit] = []
        for score, idx in scored[: max(1, min(k, 10))]:
            doc_id, title, start, end, snippet, _, _ = self._chunks[idx]
            hits.append(SearchHit(doc_id=doc_id, title=title, start=start, end=end, score=score, text=snippet))
        return hits

    def read(self, doc_id: str, start: int = 0, length: int = 800) -> dict[str, object]:
        doc = self.docs.get(doc_id)
        if doc is None:
            return {"error": f"Document not found: {doc_id}"}
        lo = max(0, start)
        hi = min(len(doc.text), lo + max(1, min(length, 2000)))
        return {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "span": [lo, hi],
            "total_chars": len(doc.text),
            "text": doc.text[lo:hi],
        }

    def list_docs(self, filter_text: str = "", limit: int = 20) -> list[dict[str, str]]:
        needle = filter_text.strip().lower()
        out: list[dict[str, str]] = []
        for doc in self.docs.values():
            if not needle or needle in doc.title.lower() or needle in doc.doc_id.lower():
                out.append({"doc_id": doc.doc_id, "title": doc.title})
                if len(out) >= limit:
                    break
        return out


_ENGLISH_MARKERS = frozenset(
    {
        "the", "and", "of", "to", "is", "that", "for", "with", "are", "this",
        "from", "by", "not", "which", "have", "were", "they", "their", "been",
        "has", "would", "will", "can", "about", "into", "more", "other", "than",
        "its", "also", "these", "those", "between", "through", "during", "however",
    }
)


def is_likely_english(text: str, min_marker_ratio: float = 0.06) -> bool:
    """Fast, zero-dependency heuristic to filter non-English full texts for legacy English-only cores."""
    toks = [t.lower() for t in _ASCII_WORD_RE.findall(text[:4000])]
    if len(toks) < 12:
        return True
    eng_hits = sum(1 for t in toks if t in _ENGLISH_MARKERS)
    return (eng_hits / len(toks)) >= min_marker_ratio


class HybridMarkdownIndex:
    """Persistent SQLite FTS5 script-aware BM25 + optional EmbeddingGemma 2 dense vector index fused via RRF."""

    def __init__(self, index_dir: Path, embedder: Embedder | None = None) -> None:
        self.index_dir = index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.index_dir / "index.sqlite"
        self.vec_path = self.index_dir / "embeddings.npy"
        self.meta_path = self.index_dir / "meta.json"
        self.embedder = embedder
        self._conn = sqlite3.connect(str(self.db_path))
        self._init_schema()
        self._vectors: np.ndarray | None = None
        if self.vec_path.exists():
            self._vectors = np.load(self.vec_path, mmap_mode="r")

    @property
    def has_vectors(self) -> bool:
        return self._vectors is not None and len(self._vectors) > 0

    @property
    def vector_dim(self) -> int | None:
        if not self.has_vectors or self._vectors is None:
            return None
        return int(self._vectors.shape[-1])

    def load_meta(self) -> dict[str, object]:
        if self.meta_path.exists():
            try:
                return dict(json.loads(self.meta_path.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                return {}
        return {}

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS docs (
                doc_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                source TEXT NOT NULL,
                text TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT NOT NULL,
                title TEXT NOT NULL,
                start_char INTEGER NOT NULL,
                end_char INTEGER NOT NULL,
                text TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                title, text, aux_tokens,
                tokenize='unicode61 remove_diacritics 2'
            );
            """
        )
        self._conn.commit()

    def build_from_documents(
        self,
        docs: list[Document],
        chunk_chars: int = 1000,
        overlap_chars: int = 150,
        embed_batch_size: int = 64,
    ) -> dict[str, int]:
        # Drop and recreate tables so FTS5 and AUTOINCREMENT chunk_ids
        # always start cleanly at 1 with zero stale rows across re-indexes.
        self._conn.executescript(
            """
            DROP TABLE IF EXISTS chunks_fts;
            DROP TABLE IF EXISTS chunks;
            DROP TABLE IF EXISTS docs;
            DELETE FROM sqlite_sequence WHERE name='chunks';
            """
        )
        self._init_schema()
        cur = self._conn.cursor()

        chunk_texts: list[str] = []
        for doc in docs:
            cur.execute(
                "INSERT INTO docs(doc_id, title, source, text) VALUES (?, ?, ?, ?)",
                (doc.doc_id, doc.title, doc.source, doc.text),
            )
            for start, end, snippet in chunk_markdown_text(doc.text, chunk_chars, overlap_chars):
                cur.execute(
                    "INSERT INTO chunks(doc_id, title, start_char, end_char, text) VALUES (?, ?, ?, ?, ?)",
                    (doc.doc_id, doc.title, start, end, snippet),
                )
                rowid = cur.lastrowid
                aux_tokens = " ".join(_tokenize_bm25(f"{doc.title} {snippet}", include_folded=True))
                cur.execute(
                    "INSERT INTO chunks_fts(rowid, title, text, aux_tokens) VALUES (?, ?, ?, ?)",
                    (rowid, doc.title, snippet, aux_tokens),
                )
                chunk_texts.append(f"{doc.title}\n{snippet}")
        self._conn.commit()

        if self.embedder is not None and chunk_texts:
            self._encode_and_save_vectors(chunk_texts, window_size=max(embed_batch_size * 256, 16_384))
        elif self.vec_path.exists():
            self.vec_path.unlink()
            self._vectors = None

        self._write_meta(docs_count=len(docs), chunks_count=len(chunk_texts))
        return {"docs": len(docs), "chunks": len(chunk_texts), "has_vectors": int(self._vectors is not None)}

    def _write_meta(self, *, docs_count: int, chunks_count: int) -> None:
        meta: dict[str, object] = {
            "docs": docs_count,
            "chunks": chunks_count,
            "has_vectors": bool(self._vectors is not None),
            "mrl_dim": int(self._vectors.shape[-1]) if self._vectors is not None else None,
            "model_id": getattr(self.embedder, "model_id", None) if self.embedder is not None else None,
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def _encode_and_save_vectors(self, chunk_texts: list[str], window_size: int = 16_384) -> None:
        """Encode chunks in large length-sorted windows and save embeddings.npy."""
        assert self.embedder is not None
        import time

        total_chunks = len(chunk_texts)
        t0 = time.perf_counter()
        batches: list[np.ndarray] = []
        for i in range(0, total_chunks, window_size):
            win = chunk_texts[i : i + window_size]
            batches.append(self.embedder.encode_documents(win))
            done = min(i + window_size, total_chunks)
            if total_chunks >= 5000:
                dt = max(time.perf_counter() - t0, 1e-6)
                rate = done / dt
                eta_min = (total_chunks - done) / max(rate, 1e-6) / 60.0
                print(
                    f"  [embed] {done:,}/{total_chunks:,} ({100.0 * done / total_chunks:.1f}%) "
                    f"| {rate:,.0f} chunks/s | ETA {eta_min:.1f} min",
                    flush=True,
                )
        mat = np.concatenate(batches, axis=0).astype(np.float32)
        np.save(self.vec_path, mat)
        self._vectors = np.load(self.vec_path, mmap_mode="r")

    def embed_existing_chunks(self, window_size: int = 16_384) -> dict[str, int]:
        """Compute & save dense vectors for an already-built SQLite chunk index without rebuilding FTS5."""
        if self.embedder is None:
            raise ValueError("embed_existing_chunks requires an embedder.")
        rows = self._conn.execute("SELECT title, text FROM chunks ORDER BY chunk_id").fetchall()
        docs_count = int(self._conn.execute("SELECT COUNT(*) FROM docs").fetchone()[0])
        chunk_texts = [f"{r[0]}\n{r[1]}" for r in rows]
        if chunk_texts:
            self._encode_and_save_vectors(chunk_texts, window_size=window_size)
        self._write_meta(docs_count=docs_count, chunks_count=len(chunk_texts))
        return {"docs": docs_count, "chunks": len(chunk_texts), "has_vectors": int(self._vectors is not None)}

    def index_markdown_directory(
        self,
        root_dir: Path | list[Path],
        chunk_chars: int = 1000,
        overlap_chars: int = 150,
        english_only: bool = False,
        clean_html: bool = True,
    ) -> dict[str, int]:
        roots = [root_dir] if isinstance(root_dir, Path) else list(root_dir)
        docs: list[Document] = []
        skipped_non_english = 0
        idx = 0
        for rdir in roots:
            files = sorted(p for p in rdir.rglob("*.md") if p.is_file())
            for path in files:
                raw_text = path.read_text(encoding="utf-8", errors="ignore").strip()
                text = clean_markdown_html(raw_text) if clean_html else raw_text
                if not text:
                    continue
                if english_only and not is_likely_english(text):
                    skipped_non_english += 1
                    continue
                idx += 1
                title = path.stem.replace("_", " ").replace("-", " ")
                for line in text.splitlines()[:5]:
                    if line.startswith("# "):
                        title = line[2:].strip()
                        break
                docs.append(
                    Document(
                        doc_id=f"d{idx:04d}",
                        title=title,
                        text=text,
                        source=f"{rdir.name}/{path.relative_to(rdir)}",
                    )
                )
        stats = self.build_from_documents(docs, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
        stats["skipped_non_english"] = skipped_non_english
        return stats

    def _bm25_ranks(self, query: str, limit: int = 20) -> list[int]:
        terms = _tokenize_bm25(query, drop_stopwords=True, include_folded=True)
        # Deduplicate while preserving order so CJK bigrams & primary words come first
        seen: set[str] = set()
        unique_terms: list[str] = []
        for t in terms:
            clean = t.replace('"', "").strip()
            if clean and clean not in seen:
                seen.add(clean)
                unique_terms.append(clean)
        if not unique_terms:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in unique_terms[:24])
        try:
            rows = self._conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                (fts_query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [int(r[0]) for r in rows]

    def _dense_ranks(self, query: str, limit: int = 20) -> list[int]:
        if self.embedder is None or self._vectors is None or len(self._vectors) == 0:
            return []
        q_vec = self.embedder.encode_queries([query])[0]
        return self._dense_ranks_from_vector(q_vec, limit=limit)

    def _dense_ranks_from_vector(self, q_vec: np.ndarray, limit: int = 20) -> list[int]:
        if self._vectors is None or len(self._vectors) == 0:
            return []
        vec = np.asarray(q_vec, dtype=np.float32)
        if vec.shape[-1] != self._vectors.shape[-1]:
            return []
        scores = self._vectors @ vec
        top_n = min(limit, len(scores))
        top_idx = np.argpartition(scores, -top_n)[-top_n:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        # SQLite autoincrement chunk_id starts at 1 after fresh build
        return [int(i) + 1 for i in top_idx]

    def search_by_vector(self, q_vec: np.ndarray, k: int = 3) -> list[SearchHit]:
        """Retrieve top-k chunks directly from a pre-normalized latent query vector."""
        if self._vectors is None or len(self._vectors) == 0:
            return []
        vec = np.asarray(q_vec, dtype=np.float32)
        if vec.shape[-1] != self._vectors.shape[-1]:
            raise ValueError(
                f"Query vector dim ({vec.shape[-1]}) does not match index vector dim ({self._vectors.shape[-1]})."
            )
        scores = self._vectors @ vec
        top_n = max(1, min(k, len(scores)))
        top_idx = np.argpartition(scores, -top_n)[-top_n:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        hits: list[SearchHit] = []
        for idx in top_idx:
            cid = int(idx) + 1
            row = self._conn.execute(
                "SELECT doc_id, title, start_char, end_char, text FROM chunks WHERE chunk_id = ?",
                (cid,),
            ).fetchone()
            if row is not None:
                hits.append(
                    SearchHit(
                        doc_id=row[0],
                        title=row[1],
                        start=int(row[2]),
                        end=int(row[3]),
                        score=float(scores[idx]),
                        text=row[4],
                    )
                )
        return hits

    def search(self, query: str, k: int = 3, rrf_k: int = 60) -> list[SearchHit]:
        pool = max(20, k * 5)
        bm25_ids = self._bm25_ranks(query, limit=pool)
        dense_ids = self._dense_ranks(query, limit=pool)

        rrf_scores: dict[int, float] = {}
        for rank, cid in enumerate(bm25_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
        for rank, cid in enumerate(dense_ids, start=1):
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        if not rrf_scores:
            return []

        top_cids = sorted(rrf_scores, key=lambda c: rrf_scores[c], reverse=True)[: max(1, min(k, 10))]
        hits: list[SearchHit] = []
        for cid in top_cids:
            row = self._conn.execute(
                "SELECT doc_id, title, start_char, end_char, text FROM chunks WHERE chunk_id = ?",
                (cid,),
            ).fetchone()
            if row is not None:
                hits.append(
                    SearchHit(
                        doc_id=row[0],
                        title=row[1],
                        start=int(row[2]),
                        end=int(row[3]),
                        score=rrf_scores[cid],
                        text=row[4],
                    )
                )
        return hits

    def read(self, doc_id: str, start: int = 0, length: int = 800) -> dict[str, object]:
        row = self._conn.execute(
            "SELECT title, text FROM docs WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return {"error": f"Document not found: {doc_id}"}
        title, text = row
        lo = max(0, start)
        hi = min(len(text), lo + max(1, min(length, 2000)))
        return {
            "doc_id": doc_id,
            "title": title,
            "span": [lo, hi],
            "total_chars": len(text),
            "text": text[lo:hi],
        }

    def list_docs(self, filter_text: str = "", limit: int = 20) -> list[dict[str, str]]:
        needle = f"%{filter_text.strip()}%"
        rows = self._conn.execute(
            "SELECT doc_id, title FROM docs WHERE title LIKE ? OR doc_id LIKE ? ORDER BY doc_id LIMIT ?",
            (needle, needle, limit),
        ).fetchall()
        return [{"doc_id": r[0], "title": r[1]} for r in rows]
