#!/usr/bin/env python3
"""Stream & pack aligned multi-script UTF-8 byte shards from HuggingFaceFW/fineweb-2 + local anchors.

Uses HfFileSystem HTTP range requests over remote Parquet row groups so only the
exact target byte budget per language is transferred. Supports optional opt-in local
UTF-8 text directories via --extra-local-dir lang=/path (never hardcoded in git).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from huggingface_hub.utils import HfHubHTTPError

from coregrad.config import load_local_paths
from coregrad.data.sources import clean_text, doc_hash_u64, is_val_hash
from coregrad.tokenizer.byte_tok import BYTE_VOCAB_SIZE, ByteTokenizer

DEFAULT_LANGS: dict[str, str] = {
    "de": "deu_Latn",
    "fr": "fra_Latn",
    "la": "lat_Latn",
    "el": "ell_Grek",
    "grc": "grc_Grek",
    "ru": "rus_Cyrl",
    "ar": "arb_Arab",
    "sa": "san_Deva",
    "hi": "hin_Deva",
    "bo": "bod_Tibt",
    "zh": "cmn_Hani",
}

_LOREM_MARKERS = ("lorem ipsum", "consectetur adipiscing", "dolor sit amet", "sed do eiusmod")
_MD_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")


def _is_clean_for_lang(code: str, text: str) -> bool:
    if code == "la":
        low = text.lower()
        if any(m in low for m in _LOREM_MARKERS):
            return False
    if code == "bo":
        tibt = sum(1 for c in text if "\u0f00" <= c <= "\u0fff")
        if tibt < 32 or tibt / max(len(text), 1) < 0.40:
            return False
    return True


def _collect_local_docs(
    code: str,
    local_dir: Path,
    seen_hashes: set[int],
    val_fraction: float = 0.05,
) -> tuple[list[bytes], list[bytes]]:
    """Scan a local directory of .txt/.md files for clean UTF-8 documents matching `code`."""
    train_docs: list[bytes] = []
    val_docs: list[bytes] = []
    if not local_dir.exists():
        raise FileNotFoundError(f"Local extra directory not found: {local_dir}")

    for p in sorted(local_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".txt", ".md"}:
            continue
        raw = p.read_bytes()
        if len(raw) < 128:
            continue
        try:
            txt = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            continue
        txt = _MD_IMG_RE.sub("", txt)
        cleaned = clean_text(txt, min_chars=64, max_chars=500_000)
        if cleaned is None or not _is_clean_for_lang(code, cleaned):
            continue
        h = doc_hash_u64(cleaned)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        encoded = cleaned.encode("utf-8")
        if is_val_hash(h, val_fraction=val_fraction):
            val_docs.append(encoded)
        else:
            train_docs.append(encoded)
    return train_docs, val_docs


def _pack_fineweb2_split(
    fs: HfFileSystem,
    code: str,
    repo_paths: list[str],
    out_file: Path,
    byte_eos: int,
    target_bytes: int,
    min_lang_score: float,
    seen_hashes: set[int],
    seed_docs: list[bytes] | None = None,
) -> dict[str, object]:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    total_tokens = 0
    total_utf8_bytes = 0
    docs_kept = 0
    docs_seen = 0

    seed_iter = iter(seed_docs or [])
    seed_exhausted = not bool(seed_docs)

    def _write_buf(f_out: object, buf: list[int]) -> None:
        nonlocal total_tokens, total_utf8_bytes
        if not buf or total_tokens >= target_bytes:
            return
        if total_tokens + len(buf) > target_bytes:
            buf = buf[: max(0, target_bytes - total_tokens)]
        np_buf = np.array(buf, dtype=np.uint16)
        f_out.write(np_buf.tobytes())  # type: ignore[attr-defined]
        total_tokens += len(buf)
        total_utf8_bytes += int((np_buf < 256).sum())

    with out_file.open("wb") as f_out:
        for rpath in repo_paths:
            if total_tokens >= target_bytes:
                break
            with fs.open(f"datasets/HuggingFaceFW/fineweb-2/{rpath}", "rb") as fh:
                pf = pq.ParquetFile(fh)
                cols = ["text"]
                has_score = "language_score" in pf.schema_arrow.names
                if has_score:
                    cols.append("language_score")
                for rg_idx in range(pf.num_row_groups):
                    if total_tokens >= target_bytes:
                        break
                    tbl = pf.read_row_group(rg_idx, columns=cols)
                    texts = tbl.column("text").to_pylist()
                    scores = tbl.column("language_score").to_pylist() if has_score else [1.0] * len(texts)
                    buf: list[int] = []
                    for txt, sc in zip(texts, scores, strict=True):
                        # Interleave opt-in local seed docs alongside FineWeb-2 docs
                        if not seed_exhausted:
                            try:
                                s_doc = next(seed_iter)
                                buf.extend(s_doc)
                                buf.append(byte_eos)
                                docs_kept += 1
                            except StopIteration:
                                seed_exhausted = True

                        docs_seen += 1
                        if not isinstance(txt, str):
                            continue
                        if sc is not None and float(sc) < min_lang_score:
                            continue
                        cleaned = clean_text(txt, min_chars=64, max_chars=200_000)
                        if cleaned is None or not _is_clean_for_lang(code, cleaned):
                            continue
                        h = doc_hash_u64(cleaned)
                        if h in seen_hashes:
                            continue
                        seen_hashes.add(h)
                        buf.extend(cleaned.encode("utf-8"))
                        buf.append(byte_eos)
                        docs_kept += 1
                    _write_buf(f_out, buf)
            if total_tokens >= target_bytes:
                break

        # Flush any remaining local seed docs if FineWeb-2 ended before target_bytes
        if not seed_exhausted and total_tokens < target_bytes:
            rem_buf: list[int] = []
            for s_doc in seed_iter:
                rem_buf.extend(s_doc)
                rem_buf.append(byte_eos)
                docs_kept += 1
                if len(rem_buf) >= 2_000_000:
                    _write_buf(f_out, rem_buf)
                    rem_buf = []
                    if total_tokens >= target_bytes:
                        break
            if rem_buf:
                _write_buf(f_out, rem_buf)

    return {
        "tokens": total_tokens,
        "utf8_bytes": total_utf8_bytes,
        "docs": docs_kept,
        "docs_scanned": docs_seen,
        "shards": [out_file.name],
    }


def _list_split_parquets(api: HfApi, subset: str, split: str) -> list[str]:
    try:
        items = list(
            api.list_repo_tree("HuggingFaceFW/fineweb-2", path_in_repo=f"data/{subset}/{split}", repo_type="dataset")
        )
    except (HfHubHTTPError, OSError):
        return []
    return sorted(f.path for f in items if getattr(f, "path", "").endswith(".parquet"))


def _copy_capped_byte_shard(src: Path, dst: Path, max_tokens: int) -> dict[str, object]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    arr = np.memmap(src, dtype=np.uint16, mode="r")
    n = min(len(arr), max_tokens)
    chunk = 8_000_000
    utf8_bytes = 0
    with dst.open("wb") as f_out:
        for i in range(0, n, chunk):
            sl = np.asarray(arr[i : min(n, i + chunk)], dtype=np.uint16)
            f_out.write(sl.tobytes())
            utf8_bytes += int((sl < 256).sum())
    return {"tokens": int(n), "utf8_bytes": int(utf8_bytes), "shards": [dst.name]}


def _parse_extra_dirs(items: list[str] | None) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Expected lang=/path for --extra-local-dir, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = Path(v.strip()).expanduser()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Build multi-script UTF-8 byte shards from FineWeb-2 + local anchors.")
    parser.add_argument("--out-subdir", type=str, default="multilingual_stage0")
    parser.add_argument("--train-bytes", type=int, default=250_000_000, help="Train bytes per language")
    parser.add_argument("--val-bytes", type=int, default=10_000_000, help="Val bytes per language")
    parser.add_argument("--anchor-train-bytes", type=int, default=500_000_000, help="Train bytes for en/code/math/cosmo")
    parser.add_argument("--anchor-val-bytes", type=int, default=12_000_000, help="Val bytes for en/code/math/cosmo")
    parser.add_argument("--min-lang-score", type=float, default=0.85)
    parser.add_argument("--langs", type=str, default="de,ru,ar,zh", help="Comma-separated FineWeb-2 short codes")
    parser.add_argument(
        "--include-reasoning-anchors",
        action="store_true",
        help="Also copy code-starcoder (as code), finemath, and cosmo from data/byte_shards/",
    )
    parser.add_argument(
        "--extra-local-dir",
        action="append",
        default=[],
        help="Optional local UTF-8 text dir as lang=/abs/path (repeatable; interleaved with FineWeb-2)",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    paths = load_local_paths()
    dst_root = paths.data_dir / args.out_subdir
    dst_root.mkdir(parents=True, exist_ok=True)
    extra_dirs = _parse_extra_dirs(args.extra_local_dir)

    byte_tok = ByteTokenizer()
    manifest_path = dst_root / "manifest.json"
    domains_out: dict[str, object] = {}
    if manifest_path.exists() and not args.overwrite:
        domains_out = dict(json.loads(manifest_path.read_text(encoding="utf-8")).get("domains", {}))

    # 1. Copy local English + optional reasoning anchors (code, finemath, cosmo)
    local_anchors = [("en", "edu-en", "HuggingFaceFW/fineweb-edu")]
    if args.include_reasoning_anchors:
        local_anchors.extend(
            [
                ("code", "code-starcoder", "bigcode/starcoderdata"),
                ("finemath", "finemath", "HuggingFaceTB/finemath"),
                ("cosmo", "cosmo", "HuggingFaceTB/smollm-corpus/cosmopedia-v2"),
            ]
        )

    for dst_name, src_name, src_label in local_anchors:
        out_dir = dst_root / dst_name
        if args.overwrite or dst_name not in domains_out or not (out_dir / "train_0000.bin").exists():
            src_dir = paths.data_dir / "byte_shards" / src_name
            if not (src_dir / "train_0000.bin").exists():
                raise FileNotFoundError(f"Missing byte shard at {src_dir}; run scripts/prepare_byte_shards.py first.")
            print(f"[pack] Copying anchor {dst_name} <- {src_name}...", flush=True)
            if out_dir.exists() and args.overwrite:
                shutil.rmtree(out_dir)
            tr = _copy_capped_byte_shard(src_dir / "train_0000.bin", out_dir / "train_0000.bin", args.anchor_train_bytes)
            va = _copy_capped_byte_shard(src_dir / "val_0000.bin", out_dir / "val_0000.bin", args.anchor_val_bytes)
            domains_out[dst_name] = {"train": tr, "val": va, "source": src_label}
            print(f"  {dst_name:10s} | train={tr['tokens']/1e6:5.1f}MB | val={va['tokens']/1e6:4.1f}MB", flush=True)

    # 2. Stream FineWeb-2 languages (+ optional local seed corpora)
    api = HfApi()
    fs = HfFileSystem()
    req_langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    for code in req_langs:
        if code not in DEFAULT_LANGS:
            raise ValueError(f"Unknown lang code {code!r}; expected subset of {sorted(DEFAULT_LANGS)}")
        subset = DEFAULT_LANGS[code]
        lang_dir = dst_root / code
        if not args.overwrite and code in domains_out and (lang_dir / "train_0000.bin").exists():
            print(f"[pack] Skipping existing {code} ({subset})", flush=True)
            continue

        t_lang = time.perf_counter()
        seen_hashes: set[int] = set()
        seed_tr: list[bytes] = []
        seed_va: list[bytes] = []
        if code in extra_dirs:
            print(f"[pack] Scanning opt-in local UTF-8 corpus for {code}...", flush=True)
            seed_tr, seed_va = _collect_local_docs(code, extra_dirs[code], seen_hashes)
            tr_mb = sum(len(b) for b in seed_tr) / 1e6
            va_mb = sum(len(b) for b in seed_va) / 1e6
            print(
                f"  local {code}: {len(seed_tr):,} train docs ({tr_mb:.1f}MB) | {len(seed_va):,} val docs ({va_mb:.1f}MB)",
                flush=True,
            )

        print(f"[pack] Streaming {code} ({subset}) from HuggingFaceFW/fineweb-2...", flush=True)
        val_pqs = _list_split_parquets(api, subset, "test")
        train_pqs = _list_split_parquets(api, subset, "train")
        if not train_pqs:
            raise RuntimeError(f"No train parquets found for {subset}")

        va = _pack_fineweb2_split(
            fs,
            code,
            val_pqs if val_pqs else train_pqs[-1:],
            lang_dir / "val_0000.bin",
            byte_tok.eos_id,
            args.val_bytes,
            args.min_lang_score,
            seen_hashes,
            seed_docs=seed_va,
        )
        tr = _pack_fineweb2_split(
            fs,
            code,
            train_pqs,
            lang_dir / "train_0000.bin",
            byte_tok.eos_id,
            args.train_bytes,
            args.min_lang_score,
            seen_hashes,
            seed_docs=seed_tr,
        )
        src_note = f"HuggingFaceFW/fineweb-2/{subset}" + (" + local-utf8" if code in extra_dirs else "")
        domains_out[code] = {"train": tr, "val": va, "source": src_note}
        print(
            f"  {code:10s} ({subset}) | train={tr['tokens']/1e6:5.1f}MB ({tr['docs']:,} docs) | "
            f"val={va['tokens']/1e6:4.1f}MB ({va['docs']:,} docs) | {time.perf_counter()-t_lang:.1f}s",
            flush=True,
        )

        manifest = {"vocab_size": BYTE_VOCAB_SIZE, "tokenizer": "utf8-byte-288", "domains": domains_out}
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    manifest = {"vocab_size": BYTE_VOCAB_SIZE, "tokenizer": "utf8-byte-288", "domains": domains_out}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {manifest_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
