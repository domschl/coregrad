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
from pyrenoia.synthetic.public_tools import _build_search_query, _random_doc_id
from pyrenoia.tools import DEFAULT_SYSTEM_PROMPT, Turn, extract_citations, format_tool_call
from pyrenoia.tools.dsl import safe_dsl as safe_calc


def _turns_to_record(source: str, turns: list[Turn]) -> dict[str, object]:
    return {"source": source, "turns": [{"role": t.role, "content": t.content} for t in turns]}


def _generate_doc_then_calc_trajectories(n: int, seed: int) -> list[dict[str, object]]:
    """Generate realistic read-document-formula/numbers -> calc() -> cited-sentence trajectories."""
    rng = random.Random(seed)
    records: list[dict[str, object]] = []

    entities_a = [
        "Helios", "Vega", "Boreal", "Caspian", "Orpheus", "Meridian", "Kestrel", "Solstice",
        "Altair", "Thales", "Kepler", "Arcturus", "Solvay", "Humboldt", "Lorentz", "Carnot",
    ]
    entities_b = [
        "Lyra", "Taurus", "Polaris", "Aurelia", "Zephyr", "Caldera", "Nimbus", "Vesper",
        "Draco", "Euclid", "Euler", "Faraday", "Maxwell", "Curie", "Gauss", "Noether",
    ]
    distractor_notes = [
        ("Archive Policy", "All laboratory records are audited annually and stored in fireproof cabinets."),
        ("Field Logistics", "Winter expeditions depart in October and carry backup battery packs."),
        ("Instrument Log", "Calibration checks are logged in UTC with three significant digits."),
        ("Editorial Note", "Historical figures are transcribed directly from original printed tables."),
    ]

    for i in range(n):
        kind = i % 5
        did_a = _random_doc_id(rng)
        did_b = _random_doc_id(rng)
        while did_b == did_a:
            did_b = _random_doc_id(rng)
        did_d = _random_doc_id(rng)
        while did_d in {did_a, did_b}:
            did_d = _random_doc_id(rng)
        dist_title, dist_text = rng.choice(distractor_notes)

        if kind == 0:
            # Read physics/engineering formula from notes, then apply calc()
            sub = rng.randrange(4)
            if sub == 0:
                th = rng.choice([400, 500, 600, 750, 800, 900, 1000])
                tc = rng.choice([200, 250, 300, 350])
                if tc >= th:
                    tc = th // 2
                title = "Thermodynamics Notes"
                note = (
                    "Carnot's theorem gives the maximum theoretical efficiency of a heat engine between "
                    "a hot reservoir T_H and cold reservoir T_C as eta = 1 - T_C / T_H."
                )
                q = f"Using the Carnot formula in the notes, what is the maximum efficiency for a hot reservoir of {th} K and cold reservoir of {tc} K?"
                expr = f"round(1 - {tc} / {th}, 4)"
                val = safe_calc(expr)
                pct = safe_calc(f"round((1 - {tc} / {th}) * 100, 2)")
                ans = (
                    f"According to {title}, Carnot efficiency is eta = 1 - T_C / T_H <|cite|>{did_a}<|/cite|>. "
                    f"For T_H = {th} K and T_C = {tc} K, the maximum efficiency is {val} ({pct}%)."
                )
            elif sub == 1:
                dist_km = rng.randint(60, 600)
                hours = rng.choice([1.5, 2, 2.5, 3, 4, 5])
                title = "Kinematics Reference"
                note = "Average speed is computed as distance divided by elapsed time: v = d / t."
                q = f"According to the kinematics reference, what is the average speed for {dist_km} km traveled in {hours} hours?"
                expr = f"round({dist_km} / {hours}, 2)"
                val = safe_calc(expr)
                ans = (
                    f"Using v = d / t from {title} <|cite|>{did_a}<|/cite|>, "
                    f"the average speed is {val} km/h."
                )
            elif sub == 2:
                mass = rng.randint(5, 120)
                vol = rng.choice([2, 4, 5, 8, 10])
                title = "Materials Handbook"
                note = "Bulk density is defined as mass divided by volume: rho = m / V."
                q = f"Using the density formula in the handbook, what is the density of a {mass} kg sample with volume {vol} m^3?"
                expr = f"round({mass} / {vol}, 2)"
                val = safe_calc(expr)
                ans = (
                    f"The Materials Handbook defines density as rho = m / V <|cite|>{did_a}<|/cite|>, "
                    f"giving {val} kg/m^3."
                )
            else:
                volts = rng.choice([12, 24, 110, 120, 220, 240])
                amps = rng.choice([0.5, 1.5, 2, 2.5, 3, 4, 5])
                title = "Electrical Engineering Notes"
                note = "Electrical power in a DC circuit equals voltage multiplied by current: P = V * I."
                q = f"Using the power formula in the electrical notes, how many watts are drawn at {volts} V and {amps} A?"
                expr = f"round({volts} * {amps}, 2)"
                val = safe_calc(expr)
                ans = (
                    f"According to {title}, power is P = V * I <|cite|>{did_a}<|/cite|>, "
                    f"so at {volts} V and {amps} A the power is {val} watts."
                )
            sq = _build_search_query(q)
            hits = [
                {"doc_id": did_a, "title": title, "span": [0, len(note)], "text": note},
                {"doc_id": did_d, "title": dist_title, "span": [0, len(dist_text)], "text": dist_text},
            ]
            rng.shuffle(hits)
            turns = [
                Turn("system", DEFAULT_SYSTEM_PROMPT),
                Turn("user", q),
                Turn("think", f"First search the documents for {sq}."),
                Turn("call", format_tool_call("search", query=sq, k=3)),
                Turn("result", json.dumps(hits, ensure_ascii=False)),
                Turn("think", f"Document {did_a} gives the formula. Now compute {expr}."),
                Turn("call", format_tool_call("calc", expr=expr)),
                Turn("result", val),
                Turn("think", f"The computed result is {val}."),
                Turn("assistant", ans),
            ]
        elif kind == 1:
            # Read birth & death year from one bio article -> compute age with calc()
            person = f"{rng.choice(entities_a)} {rng.choice(entities_b)}"
            birth = rng.randint(1550, 1940)
            age = rng.randint(35, 92)
            death = birth + age
            note = f"{person} ({birth}–{death}) was a natural philosopher and author known for early observatory catalogs."
            q = f"Using the birth and death years of {person} in the documents, how old were they when they died?"
            sq = _build_search_query(q)
            expr = f"{death} - {birth}"
            val = safe_calc(expr)
            hits = [
                {"doc_id": did_a, "title": person, "span": [0, len(note)], "text": note},
                {"doc_id": did_d, "title": dist_title, "span": [0, len(dist_text)], "text": dist_text},
            ]
            rng.shuffle(hits)
            turns = [
                Turn("system", DEFAULT_SYSTEM_PROMPT),
                Turn("user", q),
                Turn("think", f"Search the documents for {sq}."),
                Turn("call", format_tool_call("search", query=sq, k=3)),
                Turn("result", json.dumps(hits, ensure_ascii=False)),
                Turn("think", f"Document {did_a} shows {person} lived from {birth} to {death}. Compute {expr}."),
                Turn("call", format_tool_call("calc", expr=expr)),
                Turn("result", val),
                Turn("think", f"The age difference is {val} years."),
                Turn(
                    "assistant",
                    f"{person} was born in {birth} and died in {death} <|cite|>{did_a}<|/cite|>, making them {val} years old.",
                ),
            ]
        elif kind == 2:
            # Two-doc numeric comparison (heights, populations, or years) -> 2 searches + calc()
            ea = f"Mount {rng.choice(entities_a)}"
            eb = f"Mount {rng.choice(entities_b)}"
            while eb == ea:
                eb = f"Mount {rng.choice(entities_b)}"
            ha = rng.randint(4200, 8850)
            hb = rng.randint(2500, ha - 150)
            note_a = f"{ea} is a prominent summit with a surveyed elevation of {ha} meters above sea level."
            note_b = f"{eb} is a volcanic peak rising to {hb} meters above sea level."
            q = f"How many meters taller is {ea} than {eb} according to the documents?"
            expr = f"{ha} - {hb}"
            val = safe_calc(expr)
            hits_a = [
                {"doc_id": did_a, "title": ea, "span": [0, len(note_a)], "text": note_a},
                {"doc_id": did_d, "title": dist_title, "span": [0, len(dist_text)], "text": dist_text},
            ]
            hits_b = [
                {"doc_id": did_b, "title": eb, "span": [0, len(note_b)], "text": note_b},
                {"doc_id": did_d, "title": dist_title, "span": [0, len(dist_text)], "text": dist_text},
            ]
            turns = [
                Turn("system", DEFAULT_SYSTEM_PROMPT),
                Turn("user", q),
                Turn("think", f"Search for the elevation of {ea}."),
                Turn("call", format_tool_call("search", query=f"{ea} elevation meters", k=3)),
                Turn("result", json.dumps(hits_a, ensure_ascii=False)),
                Turn("think", f"Now search for the elevation of {eb}."),
                Turn("call", format_tool_call("search", query=f"{eb} elevation meters", k=3)),
                Turn("result", json.dumps(hits_b, ensure_ascii=False)),
                Turn("think", f"{ea} is {ha} m ({did_a}) and {eb} is {hb} m ({did_b}). Compute {expr}."),
                Turn("call", format_tool_call("calc", expr=expr)),
                Turn("result", val),
                Turn("think", f"The difference is {val} meters."),
                Turn(
                    "assistant",
                    f"{ea} is {ha} meters tall <|cite|>{did_a}<|/cite|> and {eb} is {hb} meters tall <|cite|>{did_b}<|/cite|>, so {ea} is {val} meters taller.",
                ),
            ]
        elif kind == 3:
            # Everyday multi-step word math (bill splitting, coffees + cake, etc.) -> calc()
            n_items = rng.randint(2, 7)
            unit_p = rng.choice([2.5, 3.25, 3.5, 4.0, 4.5, 5.25, 6.5])
            shared = rng.choice([8, 10, 12, 14, 16, 18, 20, 24])
            people = rng.choice([2, 3, 4])
            item_name = rng.choice(["coffees", "tickets", "notebooks", "sandwiches", "books"])
            shared_name = rng.choice(["cake", "pizza", "taxi fare", "delivery fee", "dessert"])
            expr1 = f"{n_items} * {unit_p}"
            v1 = safe_calc(expr1)
            expr2 = f"round({v1} + {shared} / {people}, 2)"
            v2 = safe_calc(expr2)
            q = (
                f"If I buy {n_items} {item_name} at {unit_p:.2f} euros each and split a {shared} euro "
                f"{shared_name} equally among {people} people, how much do I pay in total?"
            )
            turns = [
                Turn("system", DEFAULT_SYSTEM_PROMPT),
                Turn("user", q),
                Turn("think", f"First compute the cost of {n_items} {item_name}: {expr1}."),
                Turn("call", format_tool_call("calc", expr=expr1)),
                Turn("result", v1),
                Turn("think", f"Add my share of the {shared_name}: {expr2}."),
                Turn("call", format_tool_call("calc", expr=expr2)),
                Turn("result", v2),
                Turn("think", f"The total payment is {v2} euros."),
                Turn(
                    "assistant",
                    f"The {n_items} {item_name} cost {v1} euros and your share of the {shared_name} is {safe_calc(f'round({shared}/{people}, 2)')} euros, for a total of {v2} euros.",
                ),
            ]
        else:
            # Casual direct arithmetic / percentage / equation solve
            sub = rng.randrange(3)
            if sub == 0:
                a = rng.randint(1, 250)
                b = rng.randint(1, 250)
                op = rng.choice(["+", "-", "*"])
                expr = f"{a} {op} {b}"
                val = safe_calc(expr)
                q = rng.choice([f"Please calculate {a}{op}{b}", f"What is {a} {op} {b}?", f"Compute {a} {op} {b}."])
                ans = f"{a} {op} {b} = {val}."
            elif sub == 1:
                pct = rng.choice([5, 10, 12, 15, 18, 20, 25, 30])
                base = rng.randint(20, 1200)
                expr = f"round({base} * {pct} / 100, 2)"
                val = safe_calc(expr)
                q = f"Calculate {pct}% of {base}."
                ans = f"{pct}% of {base} is {val}."
            else:
                a = rng.randint(2, 9)
                x_val = rng.randint(2, 20)
                b = rng.randint(1, 25)
                c = a * x_val - b
                expr = f"solve({a} * x - {b} - ({c}), x)"
                val = safe_calc(expr)
                q = f"Please solve {a}*x - {b} = {c} for x."
                ans = f"Solving {a}*x - {b} = {c} gives x = {val}."
            turns = [
                Turn("system", DEFAULT_SYSTEM_PROMPT),
                Turn("user", q),
                Turn("think", f"Compute {expr} using calc."),
                Turn("call", format_tool_call("calc", expr=expr)),
                Turn("result", val),
                Turn("think", f"The result is {val}."),
                Turn("assistant", ans),
            ]
        records.append(_turns_to_record(f"doc_calc_{kind}", turns))
    return records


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
    doc_calc_recs = _generate_doc_then_calc_trajectories(args.n_doc_calc, seed=args.seed + 5)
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
