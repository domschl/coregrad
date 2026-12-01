#!/usr/bin/env python3
"""Download and index a Wikipedia lead-paragraph knowledge base (Simple EN or EN) for real-world RAG eval & chat."""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from pyrenoia.config import load_local_paths
from pyrenoia.tools import Document, EmbeddingGemma2Embedder, HybridMarkdownIndex

_DISAMBIG_RE = re.compile(r"\b(may refer to|can refer to|most commonly refers to)\b", re.IGNORECASE)
_WS_RE = re.compile(r"[ \t]+")


def extract_lead_paragraph(text: str, *, min_chars: int = 120, max_chars: int = 900) -> str | None:
    """Extract the clean opening 1-2 lead paragraphs of a Wikipedia article, skipping stubs/disambiguations."""
    if not text:
        return None
    raw_paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not raw_paras:
        return None

    # Skip disambiguation pages and stub/list intros
    first = _WS_RE.sub(" ", raw_paras[0]).strip()
    if _DISAMBIG_RE.search(first[:260]):
        return None

    lead_parts: list[str] = []
    total = 0
    for para in raw_paras[:3]:
        # Stop if we hit a section heading or boilerplate tail
        if para.startswith("==") or para.lower() in {"references", "related pages", "other websites", "see also"}:
            break
        clean = _WS_RE.sub(" ", para.replace("\n", " ")).strip()
        if not clean:
            continue
        if lead_parts and (total + len(clean) + 2 > max_chars):
            break
        lead_parts.append(clean)
        total += len(clean) + 2
        if total >= max_chars // 2 and len(lead_parts) >= 2:
            break

    lead = "\n\n".join(lead_parts).strip()
    if len(lead) > max_chars:
        # Trim cleanly at the last sentence boundary before max_chars
        cut = lead[:max_chars]
        last_dot = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        lead = (cut[: last_dot + 1] if last_dot >= min_chars else cut).strip()
    if len(lead) < min_chars:
        return None
    return lead


def ensure_wikipedia_parquet(hf_cache_dir: Path, config: str) -> list[Path]:
    """Download wikimedia/wikipedia parquet shards for `config` into hf_cache_dir if not already present."""
    local_dir = hf_cache_dir / "wikimedia" / "wikipedia"
    cfg_dir = local_dir / config
    existing = sorted(cfg_dir.glob("*.parquet")) if cfg_dir.exists() else []
    if existing:
        print(f"[cache] Found {len(existing)} parquet shard(s) in {cfg_dir}", flush=True)
        return existing

    print(f"[download] Fetching wikimedia/wikipedia ({config}) -> {local_dir} ...", flush=True)
    snapshot_download(
        repo_id="wikimedia/wikipedia",
        repo_type="dataset",
        allow_patterns=[f"{config}/*.parquet"],
        local_dir=str(local_dir),
    )
    files = sorted(cfg_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files downloaded under {cfg_dir}")
    print(f"[download] Ready: {len(files)} shard(s)", flush=True)
    return files


def load_wiki_lead_documents(
    parquet_files: list[Path],
    *,
    min_chars: int = 120,
    max_chars: int = 900,
    max_docs: int | None = None,
    min_article_chars: int = 0,
    doc_prefix: str = "w",
) -> list[Document]:
    """Read parquet shards and extract clean lead-paragraph Documents."""
    candidates: list[tuple[int, str, str, str]] = []
    skipped_disambig_list = 0
    skipped_short = 0
    total_rows = 0

    for pf_path in parquet_files:
        pf = pq.ParquetFile(pf_path)
        for batch in pf.iter_batches(batch_size=8192, columns=["id", "url", "title", "text"]):
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            urls = batch.column("url").to_pylist()
            for title, text, url in zip(titles, texts, urls, strict=True):
                total_rows += 1
                if not title or not text:
                    continue
                t = str(title).strip()
                t_low = t.lower()
                if "(disambiguation)" in t_low or t_low.startswith("list of "):
                    skipped_disambig_list += 1
                    continue
                full_len = len(text)
                if full_len < min_article_chars:
                    skipped_short += 1
                    continue
                lead = extract_lead_paragraph(str(text), min_chars=min_chars, max_chars=max_chars)
                if lead is None:
                    skipped_short += 1
                    continue
                candidates.append((full_len, t, str(url or f"wikipedia:{t}"), lead))

    if max_docs is not None and len(candidates) > max_docs:
        # Keep the most substantial articles by full article length, then sort deterministically by title
        candidates.sort(key=lambda r: (-r[0], r[1]))
        candidates = candidates[:max_docs]

    candidates.sort(key=lambda r: r[1])
    docs = [
        Document(
            doc_id=f"{doc_prefix}{i:06d}",
            title=title,
            text=lead,
            source=url,
        )
        for i, (_, title, url, lead) in enumerate(candidates, start=1)
    ]
    print(
        f"[parse] Scanned {total_rows:,} articles -> kept {len(docs):,} clean lead paragraphs "
        f"(skipped {skipped_disambig_list:,} list/disambig, {skipped_short:,} short/stubs)",
        flush=True,
    )
    return docs


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a Wikipedia lead-paragraph HybridMarkdownIndex.")
    parser.add_argument(
        "--config",
        type=str,
        default="20231101.simple",
        help="wikimedia/wikipedia config (e.g. 20231101.simple or 20231101.en)",
    )
    parser.add_argument(
        "--index-name",
        type=str,
        default="simple_wiki_leads",
        help="Output subdirectory under data/index/",
    )
    parser.add_argument("--min-chars", type=int, default=120)
    parser.add_argument("--max-chars", type=int, default=900)
    parser.add_argument("--min-article-chars", type=int, default=0)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--mrl-dim", type=int, default=256)
    parser.add_argument("--no-vectors", action="store_true", help="Build BM25/FTS5 only (skip EmbeddingGemma 2)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    paths = load_local_paths()
    parquet_files = ensure_wikipedia_parquet(paths.hf_cache_dir, args.config)
    docs = load_wiki_lead_documents(
        parquet_files,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        max_docs=args.max_docs,
        min_article_chars=args.min_article_chars,
    )

    index_dir = paths.data_dir / "index" / args.index_name
    embedder = None if args.no_vectors else EmbeddingGemma2Embedder(mrl_dim=args.mrl_dim)
    idx = HybridMarkdownIndex(index_dir, embedder=embedder)
    stats = idx.build_from_documents(docs, chunk_chars=args.max_chars + 100, overlap_chars=0)
    elapsed = time.perf_counter() - t0
    print(
        f"[done] Built {index_dir} in {elapsed / 60.0:.1f} min: "
        f"docs={stats['docs']:,}, chunks={stats['chunks']:,}, has_vectors={bool(stats['has_vectors'])}",
        flush=True,
    )

    # Quick end-to-end hybrid retrieval sanity check
    for q in (
        "Albert Einstein theory of relativity",
        "Marie Curie Nobel Prize radioactivity",
        "Mount Everest height meters Himalayas",
    ):
        hits = idx.search(q, k=3)
        top = ", ".join(f"{h.doc_id}:{h.title}" for h in hits)
        print(f"  [sanity] {q!r} -> {top}", flush=True)
    idx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
