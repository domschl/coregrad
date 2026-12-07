#!/usr/bin/env python3
"""Assemble Plan 002 Stage 2.5 v3_semantic SFT dataset (data/phase5_en_rag_v3_semantic/sft/).

Combines:
- 2x weighted verifier-gated local-teacher semantic trajectories (~43,000 rows, ~52%):
  wiki_1hop_multipart, wiki_calc_1doc, wiki_calc_2doc, hotpot_drop_semantic,
  word_math_direct, abstain_entity_clean, conceptual_qa_direct
- Clean non-conflicting existing/procedural core (~40,250 rows, ~48%):
  math-gsm8k-clean (2x), math-svamp (2x), dsl (varied), logic-dsl, calc (varied), retrieval (varied)

Strictly excludes all old regex-query SQuAD/HotpotQA/DROP templates and SmolTalk roleplay,
audits 100% of citations, tool calls, and eval blacklists, and reports token-length percentiles.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from pyrenoia.config import load_local_paths
from pyrenoia.synthetic import (
    generate_calc_tasks,
    generate_dsl_tasks,
    generate_logic_tasks,
    generate_retrieval_tasks,
    iter_gsm8k_trajectories,
    iter_svamp_trajectories,
    load_cached_public_tool_files,
)
from pyrenoia.tokenizer import PyrenoiaTokenizer
from pyrenoia.tools import (
    Turn,
    encode_masked_trajectory,
    extract_citations,
    parse_tool_call,
    validate_tool_call,
)

_TEACHER_FILES: tuple[str, ...] = (
    "wiki_1hop_multipart.jsonl",
    "wiki_calc_1doc.jsonl",
    "wiki_calc_2doc.jsonl",
    "hotpot_drop_semantic.jsonl",
    "word_math_direct.jsonl",
    "abstain_entity_clean.jsonl",
    "conceptual_qa_direct.jsonl",
)

_EVAL_BLACKLIST_TERMS: tuple[str, ...] = (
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
)


def _turns_to_record(source: str, turns: list[Turn]) -> dict[str, object]:
    return {"source": source, "turns": [{"role": t.role, "content": t.content} for t in turns]}


def _audit_records(records: list[dict[str, object]]) -> dict[str, int]:
    checked_cites = 0
    bad_cites = 0
    checked_calls = 0
    bad_calls = 0
    blacklist_hits = 0

    for rec in records:
        src = str(rec.get("source", ""))
        is_teacher = src.startswith("v3_")
        turns = rec.get("turns", [])
        if not isinstance(turns, list):
            continue
        seen_results = ""
        for t in turns:
            if not isinstance(t, dict):
                continue
            role = str(t.get("role", ""))
            content = str(t.get("content", ""))
            if is_teacher and role in ("user", "assistant"):
                low = content.lower()
                if any(re.search(rf"\b{re.escape(term)}\b", low) for term in _EVAL_BLACKLIST_TERMS):
                    blacklist_hits += 1
            if role == "result":
                seen_results += " " + content
            elif role == "call":
                checked_calls += 1
                try:
                    call = parse_tool_call(content)
                    ok, _ = validate_tool_call(call)
                    if not ok:
                        bad_calls += 1
                except (ValueError, TypeError):
                    bad_calls += 1
            elif role == "assistant":
                for cid in extract_citations(content):
                    checked_cites += 1
                    if cid not in seen_results:
                        bad_cites += 1

    return {
        "checked_cites": checked_cites,
        "bad_cites": bad_cites,
        "checked_calls": checked_calls,
        "bad_calls": bad_calls,
        "blacklist_hits": blacklist_hits,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble v3_semantic SFT train/val JSONL.")
    parser.add_argument("--teacher-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--teacher-repeats", type=int, default=2)
    parser.add_argument("--n-gsm8k-repeats", type=int, default=2)
    parser.add_argument("--n-svamp-repeats", type=int, default=2)
    parser.add_argument("--n-dsl", type=int, default=10000)
    parser.add_argument("--n-logic-dsl", type=int, default=4000)
    parser.add_argument("--n-calc", type=int, default=5000)
    parser.add_argument("--n-retrieval", type=int, default=6000)
    parser.add_argument("--calibrated", action="store_true", help="Use Stage 2.5 calibrated proportions -> phase5_en_rag_v3_calibrated/sft")
    parser.add_argument("--seed", type=int, default=5503)
    args = parser.parse_args()

    paths = load_local_paths()
    src_base = paths.data_dir / "phase5_en_rag_v3_semantic"
    teacher_dir = args.teacher_dir or (src_base / "teacher_cache")
    if args.out_dir is not None:
        out_dir = args.out_dir
    elif args.calibrated:
        out_dir = paths.data_dir / "phase5_en_rag_v3_calibrated" / "sft"
    else:
        out_dir = src_base / "sft"
    out_dir.mkdir(parents=True, exist_ok=True)

    calibrated_weights: dict[str, float] = {
        "wiki_1hop_multipart.jsonl": 2.0,
        "abstain_entity_clean.jsonl": 2.0,
        "conceptual_qa_direct.jsonl": 2.0,
        "wiki_calc_1doc.jsonl": 1.5,
        "wiki_calc_2doc.jsonl": 1.5,
        "hotpot_drop_semantic.jsonl": 1.0,
        "word_math_direct.jsonl": 1.5,
    }
    n_gsm8k_rep = 1 if args.calibrated else args.n_gsm8k_repeats
    n_svamp_rep = 2 if args.calibrated else args.n_svamp_repeats
    n_dsl = 14000 if args.calibrated and args.n_dsl == 10000 else args.n_dsl
    n_calc = 4000 if args.calibrated and args.n_calc == 5000 else args.n_calc

    records: list[dict[str, object]] = []
    teacher_recs: list[dict[str, object]] = []
    teacher_total_weighted = 0

    print("[1/4] Loading verifier-gated semantic teacher trajectories...", flush=True)
    for fname in _TEACHER_FILES:
        fpath = teacher_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing required teacher cache file: {fpath}")
        cat_recs: list[dict[str, object]] = []
        skipped_bl = 0
        with fpath.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                turns = rec.get("turns", [])
                if any(
                    str(t.get("role", "")) in ("user", "assistant")
                    and any(
                        re.search(rf"\b{re.escape(term)}\b", str(t.get("content", "")).lower())
                        for term in _EVAL_BLACKLIST_TERMS
                    )
                    for t in turns
                ):
                    skipped_bl += 1
                    continue
                cat_recs.append(rec)
        w = calibrated_weights.get(fname, float(args.teacher_repeats)) if args.calibrated else float(args.teacher_repeats)
        full_reps = int(w)
        frac = w - full_reps
        weighted_cat = (cat_recs * full_reps) + cat_recs[: round(len(cat_recs) * frac)]
        note = f" (filtered {skipped_bl} eval-blacklist)" if skipped_bl else ""
        print(f"  {fname:28s}: {len(cat_recs):,} x {w:.2f} = {len(weighted_cat):,}{note}", flush=True)
        teacher_recs.extend(cat_recs)
        teacher_total_weighted += len(weighted_cat)
        records.extend(weighted_cat)

    print("[2/4] Loading clean GSM8K + SVAMP word math...", flush=True)
    cached = load_cached_public_tool_files()
    gsm_unique = [_turns_to_record("math-gsm8k-clean", t) for t in iter_gsm8k_trajectories(cached.get("math-gsm8k", []))]
    svamp_unique = [
        _turns_to_record("math-svamp", t)
        for t in iter_svamp_trajectories(cached.get("math-svamp", []), seed=args.seed + 1)
    ]
    records.extend(gsm_unique * n_gsm8k_rep)
    records.extend(svamp_unique * n_svamp_rep)
    print(
        f"  math-gsm8k-clean: {len(gsm_unique):,} x {n_gsm8k_rep} | "
        f"math-svamp: {len(svamp_unique):,} x {n_svamp_rep}",
        flush=True,
    )

    print("[3/4] Generating varied procedural DSL, logic, calc, and retrieval core...", flush=True)
    dsl_recs = [
        _turns_to_record(f"dsl-{t.level}", t.turns)
        for t in generate_dsl_tasks(n_dsl, seed=args.seed + 2, varied=True)
    ]
    logic_recs = [
        _turns_to_record(f"dsl-logic-d{t.depth}", t.turns)
        for t in generate_logic_tasks(
            args.n_logic_dsl,
            depths=(2, 3, 4, 5),
            split="train",
            seed=args.seed + 3,
            n_distractors=3,
            cot=False,
            notation="dsl",
            open_vocab=True,
        )
    ]
    calc_recs = [
        _turns_to_record(t.category, t.turns)
        for t in generate_calc_tasks(n_calc, seed=args.seed + 4, varied=True)
    ]
    ret_recs = [
        _turns_to_record(t.category, t.turns)
        for t in generate_retrieval_tasks(args.n_retrieval, seed=args.seed + 5, split="train", varied=True)
    ]
    records.extend(dsl_recs)
    records.extend(logic_recs)
    records.extend(calc_recs)
    records.extend(ret_recs)
    print(
        f"  dsl={len(dsl_recs):,}, logic={len(logic_recs):,}, calc={len(calc_recs):,}, ret={len(ret_recs):,}",
        flush=True,
    )

    print("[4/4] Auditing citations, tool calls, blacklists & token lengths...", flush=True)
    audit = _audit_records(records)
    print(f"  audit: {audit}", flush=True)
    if audit["bad_cites"] != 0 or audit["bad_calls"] != 0 or audit["blacklist_hits"] != 0:
        raise RuntimeError(f"Audit failed: {audit}")

    tok_path = paths.data_dir / "tokenizer" / "tokenizer.json"
    if tok_path.exists():
        tok = PyrenoiaTokenizer.from_file(tok_path)
        lengths: list[int] = []
        for rec in teacher_recs:
            turns = [Turn(str(t["role"]), str(t["content"])) for t in rec["turns"]]  # type: ignore[index]
            ids, _ = encode_masked_trajectory(turns, tok, max_seq_len=8192)
            lengths.append(len(ids))
        lengths.sort()
        n = len(lengths)
        over_4k = sum(1 for ln in lengths if ln > 4096)
        print(
            f"  teacher token lengths (n={n:,}): p50={lengths[n // 2]}, "
            f"p95={lengths[int(n * 0.95)]}, p99={lengths[int(n * 0.99)]}, "
            f"max={lengths[-1]}, >4096={over_4k} ({100.0 * over_4k / max(n, 1):.2f}%)",
            flush=True,
        )

    rng = random.Random(args.seed)
    rng.shuffle(records)
    n_val = max(500, min(2000, len(records) // 50))
    val_recs = records[:n_val]
    train_recs = records[n_val:]

    for fname, subset in (("train.jsonl", train_recs), ("val.jsonl", val_recs)):
        with (out_dir / fname).open("w", encoding="utf-8") as f:
            for rec in subset:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    teacher_share = 100.0 * teacher_total_weighted / max(len(records), 1)
    print(
        f"Done -> {out_dir}: train={len(train_recs):,}, val={len(val_recs):,} "
        f"(teacher share={teacher_share:.1f}%)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
