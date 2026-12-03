#!/usr/bin/env python3
"""Build clean, leak-free English-only Phase 5.5 RAG + reasoning SFT dataset (data/phase5_en_rag/sft/).

Fixes the three Phase 3/5 data bugs discovered in the Phase 5.4 quality audit:
1. Zero hidden-title leakage in SQuAD v2 queries (only self-contained questions; queries derived strictly from question).
2. Full-sentence grounded synthesis + real multi-hop Wikipedia lead QA (HotpotQA) + read-doc-then-calc trajectories.
3. Fixed GSM8K <think> (never leaks computed numbers before <call>calc(...)) + filtered smol-smoltalk (no tool conflicts).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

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
    iter_smoltalk_trajectories,
    iter_squad_v2_trajectories,
    iter_svamp_trajectories,
    load_cached_public_tool_files,
)
from pyrenoia.tools import Turn, extract_citations


def _turns_to_record(source: str, turns: list[Turn]) -> dict[str, object]:
    return {"source": source, "turns": [{"role": t.role, "content": t.content} for t in turns]}


def _audit_records(records: list[dict[str, object]]) -> dict[str, int]:
    """Verify citation integrity across all generated records."""
    checked_cites = 0
    bad_cites = 0
    for rec in records:
        turns = rec.get("turns", [])
        if not isinstance(turns, list):
            continue
        seen_results = ""
        for t in turns:
            if not isinstance(t, dict):
                continue
            if t.get("role") == "result":
                seen_results += " " + str(t.get("content", ""))
            elif t.get("role") == "assistant":
                for cid in extract_citations(str(t.get("content", ""))):
                    checked_cites += 1
                    if cid not in seen_results:
                        bad_cites += 1
    return {"checked_cites": checked_cites, "bad_cites": bad_cites}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 5.5 clean English-only RAG + reasoning SFT JSONL.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--n-squad", type=int, default=24000)
    parser.add_argument("--n-hotpot", type=int, default=28000)
    parser.add_argument("--n-drop", type=int, default=24000)
    parser.add_argument("--n-hard-abstain", type=int, default=10000)
    parser.add_argument("--n-doc-calc", type=int, default=14000)
    parser.add_argument("--n-calc", type=int, default=10000)
    parser.add_argument("--n-retrieval", type=int, default=10000)
    parser.add_argument("--n-dsl", type=int, default=12000)
    parser.add_argument("--n-logic-dsl", type=int, default=4000)
    parser.add_argument("--n-gsm8k-repeats", type=int, default=2)
    parser.add_argument("--n-svamp-repeats", type=int, default=3)
    parser.add_argument("--n-smoltalk", type=int, default=12000)
    parser.add_argument("--no-varied", action="store_true", help="Disable Tier-2 phrasing diversity")
    parser.add_argument("--seed", type=int, default=5502)
    args = parser.parse_args()

    paths = load_local_paths()
    out_dir = args.out_dir or (paths.data_dir / "phase5_en_rag_v2" / "sft")
    out_dir.mkdir(parents=True, exist_ok=True)
    varied = not args.no_varied

    cached = load_cached_public_tool_files()
    records: list[dict[str, object]] = []

    print("[1/9] Self-contained SQuAD v2 (zero title leak, full sentences)...", flush=True)
    squad_files = cached.get("rag-squad-v2", [])
    squad_recs = [
        _turns_to_record("rag-squad-v2-clean", t)
        for t in iter_squad_v2_trajectories(squad_files, limit=args.n_squad, seed=args.seed + 1)
    ]
    records.extend(squad_recs)
    print(f"  rag-squad-v2-clean: {len(squad_recs):,}", flush=True)

    print("[2/9] HotpotQA multi-hop Wikipedia leads (concise think, zero title leak)...", flush=True)
    hotpot_files = cached.get("rag-hotpotqa", [])
    hotpot_recs = [
        _turns_to_record("rag-hotpotqa", t)
        for t in iter_hotpotqa_trajectories(hotpot_files, limit=args.n_hotpot, seed=args.seed + 2)
    ]
    records.extend(hotpot_recs)
    print(f"  rag-hotpotqa      : {len(hotpot_recs):,}", flush=True)

    print("[3/9] DROP discrete reading + arithmetic over Wikipedia passages...", flush=True)
    drop_files = cached.get("rag-drop", [])
    drop_recs = [
        _turns_to_record("rag-drop", t)
        for t in iter_drop_trajectories(drop_files, limit=args.n_drop, seed=args.seed + 3)
    ]
    records.extend(drop_recs)
    print(f"  rag-drop          : {len(drop_recs):,}", flush=True)

    print("[4/9] Entity-matched hard anti-fantasy abstention traps...", flush=True)
    abstain_recs = [
        _turns_to_record("rag-hard-abstain", t)
        for t in iter_entity_matched_abstain_trajectories(
            squad_files, hotpot_files, limit=args.n_hard_abstain, seed=args.seed + 4
        )
    ]
    records.extend(abstain_recs)
    print(f"  rag-hard-abstain  : {len(abstain_recs):,}", flush=True)

    print("[5/9] Doc-then-calc + everyday word math + casual arithmetic...", flush=True)
    doc_calc_recs = [
        _turns_to_record(src, t) for src, t in generate_doc_calc_trajectories(args.n_doc_calc, seed=args.seed + 5)
    ]
    records.extend(doc_calc_recs)
    print(f"  doc_calc + casual : {len(doc_calc_recs):,}", flush=True)

    print("[6/9] Clean GSM8K + SVAMP verified word math...", flush=True)
    gsm_files = cached.get("math-gsm8k", [])
    gsm_unique = [_turns_to_record("math-gsm8k-clean", t) for t in iter_gsm8k_trajectories(gsm_files)]
    records.extend(gsm_unique * args.n_gsm8k_repeats)
    svamp_files = cached.get("math-svamp", [])
    svamp_unique = [_turns_to_record("math-svamp", t) for t in iter_svamp_trajectories(svamp_files, seed=args.seed + 6)]
    records.extend(svamp_unique * args.n_svamp_repeats)
    print(
        f"  math-gsm8k-clean  : {len(gsm_unique):,} x {args.n_gsm8k_repeats} = {len(gsm_unique) * args.n_gsm8k_repeats:,} | "
        f"math-svamp: {len(svamp_unique):,} x {args.n_svamp_repeats} = {len(svamp_unique) * args.n_svamp_repeats:,}",
        flush=True,
    )

    print(f"[7/9] Synthetic calc + retrieval + pyrenoia-DSL (varied={varied})...", flush=True)
    calc_recs = [
        _turns_to_record(t.category, t.turns) for t in generate_calc_tasks(args.n_calc, seed=args.seed + 7, varied=varied)
    ]
    ret_recs = [
        _turns_to_record(t.category, t.turns)
        for t in generate_retrieval_tasks(args.n_retrieval, seed=args.seed + 8, split="train", varied=varied)
    ]
    dsl_recs = [
        _turns_to_record(f"dsl-{t.level}", t.turns)
        for t in generate_dsl_tasks(args.n_dsl, seed=args.seed + 9, varied=varied)
    ]
    logic_recs = [
        _turns_to_record(f"dsl-logic-d{t.depth}", t.turns)
        for t in generate_logic_tasks(
            args.n_logic_dsl,
            depths=(2, 3, 4, 5),
            split="train",
            seed=args.seed + 10,
            n_distractors=3,
            cot=False,
            notation="dsl",
            open_vocab=True,
        )
    ]
    records.extend(calc_recs)
    records.extend(ret_recs)
    records.extend(dsl_recs)
    records.extend(logic_recs)
    print(
        f"  calc={len(calc_recs):,}, ret={len(ret_recs):,}, dsl={len(dsl_recs):,}, logic={len(logic_recs):,}",
        flush=True,
    )

    print("[8/9] Filtered smol-smoltalk (conceptual/chat only, zero math/fact conflicts)...", flush=True)
    smol_files = cached.get("sft-smoltalk", [])
    smol_recs = [
        _turns_to_record("sft-smoltalk-clean", t)
        for t in iter_smoltalk_trajectories(smol_files, limit=args.n_smoltalk, filter_tool_conflicts=True)
    ]
    records.extend(smol_recs)
    print(f"  sft-smoltalk-clean: {len(smol_recs):,}", flush=True)

    print("[9/9] Auditing citations & writing train/val JSONL...", flush=True)
    audit = _audit_records(records)
    print(f"  citation audit: {audit['checked_cites']:,} checked, {audit['bad_cites']:,} mismatched", flush=True)
    if audit["bad_cites"] != 0:
        raise RuntimeError(f"Citation audit failed with {audit['bad_cites']} mismatched citations!")

    rng = random.Random(args.seed)
    rng.shuffle(records)
    n_val = max(500, min(2000, len(records) // 50))
    val_recs = records[:n_val]
    train_recs = records[n_val:]

    for fname, subset in (("train.jsonl", train_recs), ("val.jsonl", val_recs)):
        with (out_dir / fname).open("w", encoding="utf-8") as f:
            for rec in subset:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Done -> {out_dir}: train={len(train_recs):,}, val={len(val_recs):,}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
