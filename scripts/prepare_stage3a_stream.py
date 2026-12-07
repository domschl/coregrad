#!/usr/bin/env python3
"""Build Plan 003 Stage 3.A unique-seed semantic + procedural reasoning memmap stream.

Combines ~650k fresh procedural trajectories (retrieval, DSL, logic-DSL, calc, and
non-conflicting doc_calc) + 1x all 35k verifier-gated semantic teacher trajectories +
1x clean GSM8K/SVAMP, with ZERO legacy regex SQuAD/HotpotQA/DROP templates.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from pyrenoia.config import load_local_paths
from pyrenoia.synthetic import (
    generate_calc_tasks,
    generate_doc_calc_trajectories,
    generate_dsl_tasks,
    generate_logic_tasks,
    generate_retrieval_tasks,
    iter_gsm8k_trajectories,
    iter_svamp_trajectories,
    load_cached_public_tool_files,
)
from pyrenoia.tokenizer import PyrenoiaTokenizer
from pyrenoia.tools import Turn, encode_masked_trajectory, extract_citations

_WORKER_TOKENIZER: PyrenoiaTokenizer | None = None
_WORKER_SEQ_LEN: int = 4096


def _init_worker(tok_path_str: str, seq_len: int) -> None:
    global _WORKER_TOKENIZER, _WORKER_SEQ_LEN
    _WORKER_TOKENIZER = PyrenoiaTokenizer.from_file(Path(tok_path_str))
    _WORKER_SEQ_LEN = seq_len


def _audit_turns(turns: list[Turn]) -> tuple[int, int]:
    checked = 0
    bad = 0
    seen_results = ""
    for turn in turns:
        if turn.role == "result":
            seen_results += " " + turn.content
        elif turn.role == "assistant":
            for cid in extract_citations(turn.content):
                checked += 1
                if cid not in seen_results:
                    bad += 1
    return checked, bad


def _encode_turns_list(
    turns_list: list[list[Turn]],
    tokenizer: PyrenoiaTokenizer,
    seq_len: int,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int, int]:
    encoded: list[tuple[np.ndarray, np.ndarray]] = []
    checked_total = 0
    bad_total = 0
    max_len = seq_len + 1
    for turns in turns_list:
        checked, bad = _audit_turns(turns)
        checked_total += checked
        bad_total += bad
        ids, labels = encode_masked_trajectory(turns, tokenizer, max_seq_len=max_len)
        if len(ids) >= 4 and any(lbl != -100 for lbl in labels[1:]):
            ids_arr = np.asarray(ids, dtype=np.uint16)
            mask_arr = np.asarray([1 if lbl != -100 else 0 for lbl in labels], dtype=np.uint8)
            encoded.append((ids_arr, mask_arr))
    return encoded, checked_total, bad_total


def _worker_generate_chunk(
    task: tuple[str, int, int],
) -> tuple[str, list[tuple[np.ndarray, np.ndarray]], int, int]:
    kind, count, chunk_seed = task
    assert _WORKER_TOKENIZER is not None
    turns_list: list[list[Turn]]
    if kind == "retrieval":
        turns_list = [
            t.turns
            for t in generate_retrieval_tasks(count, seed=chunk_seed, split="train", varied=True)
        ]
    elif kind == "logic_dsl":
        turns_list = [
            t.turns
            for t in generate_logic_tasks(
                count,
                depths=(2, 3, 4, 5, 6),
                split="train",
                seed=chunk_seed,
                n_distractors=3,
                cot=False,
                notation="dsl",
                open_vocab=True,
            )
        ]
    elif kind == "doc_calc":
        # Exclude doc_calc_0 (formula-in-docs) so self-contained formulas never route to search()
        turns_list = [
            turns
            for src, turns in generate_doc_calc_trajectories(count, seed=chunk_seed)
            if src != "doc_calc_0"
        ]
    elif kind == "calc":
        turns_list = [t.turns for t in generate_calc_tasks(count, seed=chunk_seed, varied=True)]
    elif kind == "dsl":
        turns_list = [t.turns for t in generate_dsl_tasks(count, seed=chunk_seed, varied=True)]
    else:
        raise ValueError(f"Unknown procedural worker kind: {kind!r}")

    encoded, checked, bad = _encode_turns_list(turns_list, _WORKER_TOKENIZER, _WORKER_SEQ_LEN)
    return kind, encoded, checked, bad


def _worker_encode_chunk(
    task: tuple[str, list[list[Turn]]],
) -> tuple[str, list[tuple[np.ndarray, np.ndarray]], int, int]:
    kind, turns_list = task
    assert _WORKER_TOKENIZER is not None
    encoded, checked, bad = _encode_turns_list(turns_list, _WORKER_TOKENIZER, _WORKER_SEQ_LEN)
    return kind, encoded, checked, bad


def _make_chunks(
    kind: str,
    total: int,
    chunk_size: int,
    base_seed: int,
) -> list[tuple[str, int, int]]:
    tasks: list[tuple[str, int, int]] = []
    remaining = total
    idx = 0
    while remaining > 0:
        cur = min(chunk_size, remaining)
        tasks.append((kind, cur, base_seed + idx * 17))
        remaining -= cur
        idx += 1
    return tasks


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build Plan 003 Stage 3.A semantic + procedural reasoning memmap stream."
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--teacher-dir", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=88000)
    parser.add_argument("--n-retrieval", type=int, default=200000)
    parser.add_argument("--n-dsl", type=int, default=150000)
    parser.add_argument("--n-logic-dsl", type=int, default=120000)
    parser.add_argument("--n-calc", type=int, default=100000)
    parser.add_argument("--n-doc-calc", type=int, default=100000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    paths = load_local_paths()
    tok_path = paths.data_dir / "tokenizer" / "tokenizer.json"
    tokenizer = PyrenoiaTokenizer.from_file(tok_path)
    out_dir = args.out_dir or (
        paths.data_dir / "phase5_en_rag_v3_calibrated" / f"stage3a_stream_{args.seq_len}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher_dir = args.teacher_dir or (paths.data_dir / "phase5_en_rag_v3_semantic" / "teacher_cache")

    workers = max(1, min(args.workers, os.cpu_count() or 1))
    print(
        f"Building Stage 3.A stream -> {out_dir} | seq_len={args.seq_len} | workers={workers}",
        flush=True,
    )

    proc_tasks: list[tuple[str, int, int]] = []
    proc_tasks.extend(_make_chunks("retrieval", args.n_retrieval, 10000, args.seed + 10000))
    proc_tasks.extend(_make_chunks("dsl", args.n_dsl, 2500, args.seed + 20000))
    proc_tasks.extend(_make_chunks("logic_dsl", args.n_logic_dsl, 10000, args.seed + 30000))
    proc_tasks.extend(_make_chunks("calc", args.n_calc, 10000, args.seed + 40000))
    proc_tasks.extend(_make_chunks("doc_calc", args.n_doc_calc, 10000, args.seed + 50000))

    encoded_examples: list[tuple[np.ndarray, np.ndarray]] = []
    source_counts: dict[str, int] = {}
    checked_cites = 0
    bad_cites = 0

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(tok_path), args.seq_len),
    ) as pool:
        print(f"[1/3] Generating & encoding {len(proc_tasks)} procedural chunks...", flush=True)
        for kind, chunk_enc, checked, bad in pool.map(_worker_generate_chunk, proc_tasks):
            encoded_examples.extend(chunk_enc)
            source_counts[kind] = source_counts.get(kind, 0) + len(chunk_enc)
            checked_cites += checked
            bad_cites += bad

        print(
            f"  procedural complete in {time.perf_counter() - t0:.1f}s -> "
            f"{len(encoded_examples):,} examples ({checked_cites:,} cites, {bad_cites} bad)",
            flush=True,
        )

        print("[2/3] Loading 1x verified semantic teacher + clean GSM8K/SVAMP...", flush=True)
        human_batches: list[tuple[str, list[list[Turn]]]] = []
        for fname in sorted(teacher_dir.glob("*.jsonl")):
            t_list: list[list[Turn]] = []
            with fname.open("r", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)
                    t_list.append([Turn(str(t["role"]), str(t["content"])) for t in rec["turns"]])
            for s in range(0, len(t_list), 5000):
                human_batches.append((f"teacher_{fname.stem}", t_list[s : s + 5000]))

        cached = load_cached_public_tool_files()
        gsm_list = list(iter_gsm8k_trajectories(cached.get("math-gsm8k", [])))
        svamp_list = list(iter_svamp_trajectories(cached.get("math-svamp", []), seed=args.seed + 505))
        for h_kind, t_list in (("math-gsm8k-clean", gsm_list), ("math-svamp", svamp_list)):
            for s in range(0, len(t_list), 5000):
                human_batches.append((h_kind, t_list[s : s + 5000]))

        for kind, chunk_enc, checked, bad in pool.map(_worker_encode_chunk, human_batches):
            encoded_examples.extend(chunk_enc)
            source_counts[kind] = source_counts.get(kind, 0) + len(chunk_enc)
            checked_cites += checked
            bad_cites += bad

    if bad_cites != 0:
        raise RuntimeError(f"Citation audit failed with {bad_cites} mismatched citations!")

    n_examples = len(encoded_examples)
    print(
        f"[3/3] Packing {n_examples:,} examples ({checked_cites:,} cites, 0 bad) into {args.seq_len + 1}-tok rows...",
        flush=True,
    )
    order = list(range(n_examples))
    random.Random(args.seed).shuffle(order)

    row_width = args.seq_len + 1
    pad_id = tokenizer.pad_id
    cur_ids = np.full(row_width, pad_id, dtype=np.uint16)
    cur_mask = np.zeros(row_width, dtype=np.uint8)
    cur_len = 0
    num_rows = 0
    trainable_tokens = 0
    skipped_empty_rows = 0

    ids_path = out_dir / "ids.bin"
    mask_path = out_dir / "mask.bin"

    def _flush_row(f_ids: Any, f_mask: Any) -> None:
        nonlocal num_rows, trainable_tokens, skipped_empty_rows, cur_len
        if cur_len == 0:
            return
        if not cur_mask[1:].any():
            skipped_empty_rows += 1
        else:
            cur_ids.tofile(f_ids)
            cur_mask.tofile(f_mask)
            num_rows += 1
            trainable_tokens += int(cur_mask[1:].sum())
        cur_ids.fill(pad_id)
        cur_mask.fill(0)
        cur_len = 0

    with ids_path.open("wb") as f_ids, mask_path.open("wb") as f_mask:
        for idx in order:
            ex_ids, ex_mask = encoded_examples[idx]
            ex_len = min(int(ex_ids.shape[0]), row_width)
            if cur_len > 0 and cur_len + ex_len > row_width:
                _flush_row(f_ids, f_mask)
            cur_ids[cur_len : cur_len + ex_len] = ex_ids[:ex_len]
            cur_mask[cur_len : cur_len + ex_len] = ex_mask[:ex_len]
            cur_len += ex_len
        _flush_row(f_ids, f_mask)

    total_tokens = num_rows * args.seq_len
    meta: dict[str, Any] = {
        "num_rows": num_rows,
        "seq_len": args.seq_len,
        "vocab_size": tokenizer.vocab_size,
        "n_examples": n_examples,
        "total_tokens": total_tokens,
        "trainable_tokens": trainable_tokens,
        "trainable_fraction": round(trainable_tokens / max(total_tokens, 1), 6),
        "skipped_empty_rows": skipped_empty_rows,
        "checked_cites": checked_cites,
        "bad_cites": bad_cites,
        "seed": args.seed,
        "sources": dict(sorted(source_counts.items())),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(
        f"Done in {elapsed:.1f}s -> {out_dir}\n"
        f"  rows={num_rows:,} | total_tokens={total_tokens/1e6:.2f}M | "
        f"trainable={trainable_tokens/1e6:.2f}M ({100.0 * trainable_tokens / max(total_tokens, 1):.1f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
