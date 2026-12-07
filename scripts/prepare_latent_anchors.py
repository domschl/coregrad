#!/usr/bin/env python3
"""Build precomputed EmbeddingGemma 2 (256d) semantic anchor bank for prelude/loop latent alignment.

Samples 100,000 clean <=256-token English passages (60% non-blacklisted Simple Wikipedia leads,
40% decoded FineWeb-Edu / FineMath / StarCoder windows), encodes them once with frozen
google/embeddinggemma-2 (256d MRL BF16), and writes memory-mappable train/val arrays into
data/align_anchors_256/.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import time
from pathlib import Path

import numpy as np

from pyrenoia.config import load_local_paths
from pyrenoia.tokenizer import PyrenoiaTokenizer
from pyrenoia.tools.retriever import EmbeddingGemma2Embedder

_BLACKLIST_TERMS: tuple[str, ...] = (
    "marie curie",
    "albert einstein",
    "world wide web",
    "tim berners-lee",
    "switzerland",
    "mount everest",
    "apollo 11",
    "neil armstrong",
    "charles darwin",
    "isaac newton",
    "william shakespeare",
    "penicillin",
    "alexander fleming",
    "alan turing",
    "world war ii",
    "ada lovelace",
    "french revolution",
    "world war i",
    "eiffel tower",
    "fifa world cup",
    "vibranium",
    "new atlantis",
    "hash table",
    "binary search",
)
_BLACKLIST_RE = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in _BLACKLIST_TERMS) + r")\b", re.IGNORECASE)


def _sample_wiki_passages(
    db_path: Path, tok: PyrenoiaTokenizer, n_target: int, max_len: int, rng: random.Random
) -> list[tuple[str, list[int]]]:
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT title, text FROM docs").fetchall()
    conn.close()
    rng.shuffle(rows)
    out: list[tuple[str, list[int]]] = []
    for title, text in rows:
        t = str(title).strip()
        txt = str(text).strip()
        if not t or len(txt) < 160:
            continue
        if _BLACKLIST_RE.search(t) or _BLACKLIST_RE.search(txt):
            continue
        ids = tok.encode(txt)[:max_len]
        if 40 <= len(ids) <= max_len:
            out.append((txt[:1200], ids))
            if len(out) >= n_target:
                break
    return out


def _sample_shard_passages(
    shards_dir: Path,
    tok: PyrenoiaTokenizer,
    counts_by_domain: dict[str, int],
    max_len: int,
    rng: random.Random,
) -> list[tuple[str, list[int]]]:
    manifest = json.loads((shards_dir / "manifest.json").read_text(encoding="utf-8"))
    out: list[tuple[str, list[int]]] = []
    for dom, target in counts_by_domain.items():
        dom_info = manifest.get("domains", {}).get(dom, {})
        shard_names = dom_info.get("train", {}).get("shards", [])
        if not shard_names:
            continue
        collected = 0
        shard_idx = 0
        while collected < target and shard_idx < len(shard_names) * 4:
            sname = shard_names[shard_idx % len(shard_names)]
            shard_idx += 1
            arr = np.memmap(shards_dir / dom / sname, dtype=np.uint16, mode="r")
            if len(arr) <= max_len + 10:
                continue
            for _ in range(min(400, target - collected)):
                pos = rng.randint(0, len(arr) - max_len - 1)
                win = [int(x) for x in arr[pos : pos + max_len] if int(x) < tok.vocab_size]
                if len(win) < 40:
                    continue
                txt = tok.decode(win).strip()
                if len(txt) < 120 or _BLACKLIST_RE.search(txt):
                    continue
                re_ids = tok.encode(txt)[:max_len]
                if 40 <= len(re_ids) <= max_len:
                    out.append((txt[:1200], re_ids))
                    collected += 1
                    if collected >= target:
                        break
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Precompute EmbeddingGemma 2 semantic anchors.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-wiki", type=int, default=60000)
    parser.add_argument("--n-edu", type=int, default=25000)
    parser.add_argument("--n-math", type=int, default=10000)
    parser.add_argument("--n-code", type=int, default=5000)
    parser.add_argument("--n-val", type=int, default=2000)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=3001)
    args = parser.parse_args()

    paths = load_local_paths()
    out_dir = args.out_dir or (paths.data_dir / "align_anchors_256")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = PyrenoiaTokenizer.from_file(paths.data_dir / "tokenizer" / "tokenizer.json")
    rng = random.Random(args.seed)

    t0 = time.perf_counter()
    print("[1/3] Sampling clean Wikipedia & shard passages...", flush=True)
    wiki_items = _sample_wiki_passages(
        paths.data_dir / "index" / "simple_wiki_leads" / "index.sqlite",
        tok,
        args.n_wiki,
        args.max_len,
        rng,
    )
    shard_items = _sample_shard_passages(
        paths.data_dir / "shards",
        tok,
        {"edu-en": args.n_edu, "finemath": args.n_math, "code-starcoder": args.n_code},
        args.max_len,
        rng,
    )
    items = wiki_items + shard_items
    rng.shuffle(items)
    n_total = len(items)
    print(f"  Sampled {len(wiki_items):,} wiki + {len(shard_items):,} shard = {n_total:,} passages", flush=True)

    texts = [t for t, _ in items]
    ids_mat = np.zeros((n_total, args.max_len), dtype=np.uint16)
    lens_arr = np.zeros((n_total,), dtype=np.int32)
    for i, (_, tok_ids) in enumerate(items):
        ln = len(tok_ids)
        ids_mat[i, :ln] = tok_ids
        lens_arr[i] = ln

    print("[2/3] Encoding with EmbeddingGemma 2 (256d MRL BF16)...", flush=True)
    embedder = EmbeddingGemma2Embedder(
        mrl_dim=256, batch_size=args.batch_size, max_seq_length=args.max_len, use_bf16=True
    )
    embs = embedder.encode_documents(texts)
    if not np.isfinite(embs).all():
        raise RuntimeError("Non-finite embeddings produced by EmbeddingGemma2Embedder!")
    embs_fp16 = embs.astype(np.float16)

    print("[3/3] Writing train/val memory-mapped anchor arrays...", flush=True)
    n_val = min(args.n_val, max(200, n_total // 20))
    n_train = n_total - n_val
    np.save(out_dir / "val_ids.npy", ids_mat[:n_val])
    np.save(out_dir / "val_lens.npy", lens_arr[:n_val])
    np.save(out_dir / "val_embs.npy", embs_fp16[:n_val])
    np.save(out_dir / "train_ids.npy", ids_mat[n_val:])
    np.save(out_dir / "train_lens.npy", lens_arr[n_val:])
    np.save(out_dir / "train_embs.npy", embs_fp16[n_val:])
    meta = {
        "n_train": n_train,
        "n_val": n_val,
        "max_len": args.max_len,
        "dim": int(embs_fp16.shape[1]),
        "n_wiki": len(wiki_items),
        "n_shard": len(shard_items),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done -> {out_dir}: {meta}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
