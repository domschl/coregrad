#!/usr/bin/env python3
"""Build Stage A unique-seed ~300M-token procedural+human reasoning stream (binary memmap).

Generates a high-diversity reasoning stream (~80% fresh varied procedural tasks across
retrieval, logic-DSL, doc-calc, calc, and DSL; ~20% 1x human open QA/math), verifies
zero citation mismatches, encodes with assistant/think/call masking, packs to seq_len+1
rows, and writes uint16 ids.bin + uint8 mask.bin + meta.json for _PackedSFTCycle.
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
    iter_drop_trajectories,
    iter_entity_matched_abstain_trajectories,
    iter_gsm8k_trajectories,
    iter_hotpotqa_trajectories,
    iter_squad_v2_trajectories,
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
    """Verify every <|cite|>doc_id<|/cite|> in assistant turns appeared in a prior tool result."""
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
        turns_list = [turns for _, turns in generate_doc_calc_trajectories(count, seed=chunk_seed)]
    elif kind == "calc":
        turns_list = [t.turns for t in generate_calc_tasks(count, seed=chunk_seed, varied=True)]
    elif kind == "dsl":
        turns_list = [t.turns for t in generate_dsl_tasks(count, seed=chunk_seed, varied=True)]
    else:
        raise ValueError(f"Unknown procedural worker kind: {kind!r}")

    encoded, checked, bad = _encode_turns_list(turns_list, _WORKER_TOKENIZER, _WORKER_SEQ_LEN)
    return kind, encoded, checked, bad


def _worker_encode_human_chunk(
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
        description="Build unique-seed Stage A procedural+human reasoning memmap stream."
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=77000)
    parser.add_argument("--n-retrieval", type=int, default=220000)
    parser.add_argument("--n-logic-dsl", type=int, default=120000)
    parser.add_argument("--n-doc-calc", type=int, default=120000)
    parser.add_argument("--n-calc", type=int, default=120000)
    parser.add_argument("--n-dsl", type=int, default=60000)
    parser.add_argument("--n-drop", type=int, default=35000)
    parser.add_argument("--n-hotpot", type=int, default=25000)
    parser.add_argument("--n-squad", type=int, default=15000)
    parser.add_argument("--n-hard-abstain", type=int, default=10000)
    parser.add_argument("--n-gsm8k-repeats", type=int, default=1)
    parser.add_argument("--n-svamp-repeats", type=int, default=1)
    args = parser.parse_args()

    t0 = time.perf_counter()
    paths = load_local_paths()
    tok_path = paths.data_dir / "tokenizer" / "tokenizer.json"
    tokenizer = PyrenoiaTokenizer.from_file(tok_path)
    out_dir = args.out_dir or (
        paths.data_dir / "phase5_en_rag_v2" / f"plateau_stream_{args.seq_len}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    workers = max(1, min(args.workers, os.cpu_count() or 1))
    print(
        f"Building Stage A plateau stream -> {out_dir} | seq_len={args.seq_len} | "
        f"workers={workers} | seed={args.seed}",
        flush=True,
    )

    proc_tasks: list[tuple[str, int, int]] = []
    proc_tasks.extend(_make_chunks("retrieval", args.n_retrieval, 10000, args.seed + 10000))
    proc_tasks.extend(_make_chunks("logic_dsl", args.n_logic_dsl, 10000, args.seed + 20000))
    proc_tasks.extend(_make_chunks("doc_calc", args.n_doc_calc, 10000, args.seed + 30000))
    proc_tasks.extend(_make_chunks("calc", args.n_calc, 10000, args.seed + 40000))
    proc_tasks.extend(_make_chunks("dsl", args.n_dsl, 2500, args.seed + 50000))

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
            f"{len(encoded_examples):,} examples ({checked_cites:,} cites checked, {bad_cites} bad)",
            flush=True,
        )

        print("[2/3] Loading 1x human corpora (DROP/HotpotQA/SQuAD/Hard-Abstain/GSM8K/SVAMP)...", flush=True)
        cached = load_cached_public_tool_files()
        squad_files = cached.get("rag-squad-v2", [])
        hotpot_files = cached.get("rag-hotpotqa", [])
        human_batches: list[tuple[str, list[list[Turn]]]] = []

        human_iters: list[tuple[str, Any]] = [
            (
                "rag-drop",
                iter_drop_trajectories(
                    cached.get("rag-drop", []), limit=args.n_drop, seed=args.seed + 501
                ),
            ),
            (
                "rag-hotpotqa",
                iter_hotpotqa_trajectories(
                    hotpot_files, limit=args.n_hotpot, seed=args.seed + 502
                ),
            ),
            (
                "rag-squad-v2-clean",
                iter_squad_v2_trajectories(
                    squad_files, limit=args.n_squad, seed=args.seed + 503
                ),
            ),
            (
                "rag-hard-abstain",
                iter_entity_matched_abstain_trajectories(
                    squad_files, hotpot_files, limit=args.n_hard_abstain, seed=args.seed + 504
                ),
            ),
            (
                "math-gsm8k-clean",
                list(iter_gsm8k_trajectories(cached.get("math-gsm8k", [])))
                * max(0, args.n_gsm8k_repeats),
            ),
            (
                "math-svamp",
                list(iter_svamp_trajectories(cached.get("math-svamp", []), seed=args.seed + 505))
                * max(0, args.n_svamp_repeats),
            ),
        ]
        for h_kind, it in human_iters:
            buf: list[list[Turn]] = []
            for turns in it:
                buf.append(turns)
                if len(buf) >= 5000:
                    human_batches.append((h_kind, buf))
                    buf = []
            if buf:
                human_batches.append((h_kind, buf))

        for kind, chunk_enc, checked, bad in pool.map(_worker_encode_human_chunk, human_batches):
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
