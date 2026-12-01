#!/usr/bin/env python3
"""Build Phase 5.3B Stage 2 multilingual + Phase 5 SFT dataset (data/phase5_byte/sft/).

Combines all 193,250 Phase 5 English tool/retrieval/chat/pyrenoia-DSL trajectories with
16,000 programmatically verified localized tool-use & grounded-retrieval trajectories across
the 8 non-English Stage 1 languages (de, fr, la, grc, ar, sa, bo, zh), teaching the
cognitive core to invoke universal ASCII calc(...)/pyrenoia-DSL/search(...) from any script
and answer + cite in the user's language.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from pyrenoia.config import load_local_paths
from pyrenoia.tokenizer.special_tokens import CITE_END, CITE_START
from pyrenoia.tools import (
    DEFAULT_SYSTEM_PROMPT,
    Turn,
    format_tool_call,
)
from pyrenoia.tools.dsl import safe_dsl as eval_dsl

# Language templates: (calc_arith, calc_sum_range, calc_solve, search_q, answer_fmt, abstain_fmt)
_LANG_TEMPLATES: dict[str, dict[str, str]] = {
    "de": {
        "arith": "Berechne genau: {a} * {b} + {c}.",
        "range": "Berechne die Summe aller ganzen Zahlen von 1 bis {n}.",
        "solve": "Löse die Gleichung {a}*x + {b} = {rhs} nach x.",
        "ans": "Das Ergebnis ist {val}.",
        "search_q": "Was ist der Wert von {entity} ({attr}) in der Bibliothek?",
        "search_doc": "Eintrag {entity}: {attr} beträgt {val}. Quelle: Archiv {year}.",
        "search_ans": "Laut den abgerufenen Dokumenten beträgt {attr} von {entity} {val} {cite}.",
        "abstain_q": "Wie lautet der geheime Code von {entity} im Jahr {year}?",
        "abstain_ans": "Die abgerufenen Dokumente enthalten keine Antwort auf diese Frage.",
        "attr": "Kennzahl",
    },
    "fr": {
        "arith": "Calcule exactement : {a} * {b} + {c}.",
        "range": "Calcule la somme des entiers de 1 à {n}.",
        "solve": "Résous l'équation {a}*x + {b} = {rhs} pour x.",
        "ans": "Le résultat est {val}.",
        "search_q": "Quelle est la valeur de {entity} ({attr}) dans les documents ?",
        "search_doc": "Notice {entity} : {attr} est égal à {val} (archive {year}).",
        "search_ans": "Selon les documents trouvés, {attr} de {entity} est {val} {cite}.",
        "abstain_q": "Quel est le numéro secret de {entity} en {year} ?",
        "abstain_ans": "Les documents récupérés ne contiennent pas cette information.",
        "attr": "indice",
    },
    "la": {
        "arith": "Computa exacte: {a} * {b} + {c}.",
        "range": "Computa summam numerorum integrorum ab 1 usque ad {n}.",
        "solve": "Solve aequationem {a}*x + {b} = {rhs} pro x.",
        "ans": "Numerus exactus est {val}.",
        "search_q": "Quid est {attr} rei {entity} in tabulario?",
        "search_doc": "De {entity}: {attr} est {val}, anno {year} scriptum.",
        "search_ans": "Secundum documenta, {attr} rei {entity} est {val} {cite}.",
        "abstain_q": "Quid est nomen arcanum {entity} anno {year}?",
        "abstain_ans": "Documenta inventa responsum ad hanc quaestionem non continent.",
        "attr": "mensura",
    },
    "grc": {
        "arith": "Λόγισαι ἀκριβῶς· {a} * {b} + {c}.",
        "range": "Εὑρὲ τὸ ἄθροισμα τῶν ἀριθμῶν ἀπὸ 1 ἕως {n}.",
        "solve": "Λῦσον τὴν ἐξίσωσιν {a}*x + {b} = {rhs} πρὸς x.",
        "ans": "Ὁ ἀριθμός ἐστιν {val}.",
        "search_q": "Τί ἐστι τὸ {attr} τοῦ {entity} ἐν τοῖς βιβλίοις;",
        "search_doc": "Περὶ {entity}· τὸ {attr} ἐστὶν {val} (ἔτος {year}).",
        "search_ans": "Κατὰ τὰ εὑρεθέντα βιβλία, τὸ {attr} τοῦ {entity} ἐστὶν {val} {cite}.",
        "abstain_q": "Τί ἐστι τὸ ἀπόρρητον σημεῖον τοῦ {entity} ἐν ἔτει {year};",
        "abstain_ans": "Τὰ βιβλία οὐκ ἔχουσιν ἀπόκρισιν πρὸς ταύτην τὴν ἐρώτησιν.",
        "attr": "μέτρον",
    },
    "ar": {
        "arith": "احسب بدقة: {a} * {b} + {c}.",
        "range": "احسب مجموع الأعداد الصحيحة من 1 إلى {n}.",
        "solve": "حل المعادلة {a}*x + {b} = {rhs} لإيجاد x.",
        "ans": "النتيجة هي {val}.",
        "search_q": "ما هي قيمة {attr} الخاصة بـ {entity} في الوثائق؟",
        "search_doc": "سجل {entity}: قيمة {attr} هي {val} (أرشيف {year}).",
        "search_ans": "وفقاً للوثائق المسترجعة، فإن {attr} لـ {entity} هو {val} {cite}.",
        "abstain_q": "ما هو الرمز السري لـ {entity} في عام {year}؟",
        "abstain_ans": "لا تحتوي الوثائق المسترجعة على إجابة لهذا السؤال.",
        "attr": "المقياس",
    },
    "sa": {
        "arith": "गणयतु यथार्थम्: {a} * {b} + {c}।",
        "range": "१ तः {n} पर्यन्तं संख्यानां योगं गणयतु।",
        "solve": "{a}*x + {b} = {rhs} इति समीकरणं x कृते साधयतु।",
        "ans": "उत्तरम् {val} अस्ति।",
        "search_q": "ग्रन्थेषु {entity} इत्यस्य {attr} किम् अस्ति?",
        "search_doc": "{entity} विवरणम्: {attr} मानम् {val} अस्ति (वर्षम् {year})।",
        "search_ans": "प्राप्तग्रन्थानुसारं {entity} इत्यस्य {attr} {val} अस्ति {cite}।",
        "abstain_q": "{year} वर्षे {entity} इत्यस्य गुप्तसंकेतः कः आसीत्?",
        "abstain_ans": "प्राप्तग्रन्थेषु अस्य प्रश्नस्य उत्तरं न विद्यते।",
        "attr": "प्रमाणम्",
    },
    "bo": {
        "arith": "ཞིབ་ཏུ་རྩིས་རྒྱོབས། {a} * {b} + {c} ཅི་ཙམ་ཡིན།",
        "range": "1 ནས་ {n} བར་གྱི་གྲངས་ཀའི་བསྡོམས་རྩིས་རྒྱོབས།",
        "solve": "{a}*x + {b} = {rhs} ཡི་ x ཡི་རིན་ཐང་རྩིས་རྒྱོབས།",
        "ans": "ལན་ནི་ {val} ཡིན།",
        "search_q": "ཡིག་ཆའི་ནང་ {entity} ཡི་{attr}ཅི་ཙམ་ཡིན།",
        "search_doc": "{entity} ཐོ་འགོད། {attr} ནི་ {val} ཡིན། ལོ་ {year}།",
        "search_ans": "རྙེད་པའི་ཡིག་ཆ་ལྟར་ན་ {entity} ཡི་{attr}ནི་ {val} ཡིན {cite}།",
        "abstain_q": "ལོ་ {year} ལ་ {entity} ཡི་གསང་བའི་ཨང་གྲངས་ཅི་ཡིན།",
        "abstain_ans": "རྙེད་པའི་ཡིག་ཆའི་ནང་དྲི་བ་འདིའི་ལན་མེད།",
        "attr": "ཚད",
    },
    "zh": {
        "arith": "请精确计算：{a} * {b} + {c}。",
        "range": "请计算从 1 到 {n} 的所有整数之和。",
        "solve": "求解方程 {a}*x + {b} = {rhs} 中的 x。",
        "ans": "计算结果是 {val}。",
        "search_q": "在检索文档中，{entity} 的{attr}是多少？",
        "search_doc": "{entity} 档案：{attr}为 {val}（记录年份 {year}）。",
        "search_ans": "根据检索到的文档，{entity} 的{attr}为 {val} {cite}。",
        "abstain_q": "{entity} 在 {year} 年的保密编号是多少？",
        "abstain_ans": "检索到的文档中没有包含该问题的答案。",
        "attr": "数值",
    },
}

_SYLLABLES = (
    "kal", "ven", "tor", "mar", "sol", "ren", "tal", "kor", "bel", "dar",
    "nor", "sel", "val", "mir", "zar", "pel", "lin", "vor", "dan", "fer",
)


def _rand_entity(rng: random.Random) -> str:
    return (rng.choice(_SYLLABLES) + rng.choice(_SYLLABLES) + rng.choice(_SYLLABLES)).capitalize()


def _generate_lang_records(lang: str, count: int, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    tpl = _LANG_TEMPLATES[lang]
    records: list[dict[str, object]] = []

    for i in range(count):
        kind = i % 5
        turns: list[Turn] = [Turn("system", DEFAULT_SYSTEM_PROMPT)]
        if kind == 0:
            # Arithmetic via calc(...)
            a, b, c = rng.randint(12, 999), rng.randint(3, 97), rng.randint(5, 500)
            expr = f"{a} * {b} + {c}"
            val = eval_dsl(expr)
            turns.append(Turn("user", tpl["arith"].format(a=a, b=b, c=c)))
            turns.append(Turn("call", format_tool_call("calc", expr=expr)))
            turns.append(Turn("result", str(val)))
            turns.append(Turn("assistant", tpl["ans"].format(val=val)))
        elif kind == 1:
            # pyrenoia-DSL pipeline: 1..n |> sum
            n = rng.randint(10, 250)
            expr = f"1..{n} |> sum"
            val = eval_dsl(expr)
            turns.append(Turn("user", tpl["range"].format(n=n)))
            turns.append(Turn("call", format_tool_call("calc", expr=expr)))
            turns.append(Turn("result", str(val)))
            turns.append(Turn("assistant", tpl["ans"].format(val=val)))
        elif kind == 2:
            # pyrenoia-DSL SymPy solve(...)
            a = rng.randint(2, 19)
            x_true = rng.randint(2, 45)
            b = rng.randint(1, 80)
            rhs = a * x_true + b
            expr = f"solve({a} * x + {b} - {rhs}, x)"
            val = eval_dsl(expr)
            turns.append(Turn("user", tpl["solve"].format(a=a, b=b, rhs=rhs)))
            turns.append(Turn("call", format_tool_call("calc", expr=expr)))
            turns.append(Turn("result", str(val)))
            turns.append(Turn("assistant", tpl["ans"].format(val=val)))
        elif kind == 3:
            # Grounded multilingual search + citation (matches canonical Phase 3/5 hit schema)
            ent = _rand_entity(rng)
            dist = _rand_entity(rng)
            val = str(rng.randint(101, 9999))
            dval = str(rng.randint(101, 9999))
            yr = rng.randint(1810, 2045)
            doc_id = f"{lang}_doc_{i:05d}"
            dist_id = f"{lang}_doc_{i + 50000:05d}"
            txt_gold = tpl["search_doc"].format(entity=ent, attr=tpl["attr"], val=val, year=yr)
            txt_dist = tpl["search_doc"].format(entity=dist, attr=tpl["attr"], val=dval, year=yr - 3)
            hits = [
                {"doc_id": doc_id, "title": ent, "span": [0, len(txt_gold)], "text": txt_gold},
                {"doc_id": dist_id, "title": dist, "span": [0, len(txt_dist)], "text": txt_dist},
            ]
            rng.shuffle(hits)
            cite = f"{CITE_START}{doc_id}{CITE_END}"
            turns.append(Turn("user", tpl["search_q"].format(entity=ent, attr=tpl["attr"])))
            turns.append(Turn("call", format_tool_call("search", query=f"{ent} {tpl['attr']}", k=2)))
            turns.append(Turn("result", json.dumps(hits, ensure_ascii=False)))
            turns.append(Turn("assistant", tpl["search_ans"].format(entity=ent, attr=tpl["attr"], val=val, cite=cite)))
        else:
            # Clean multilingual abstention
            ent = _rand_entity(rng)
            other = _rand_entity(rng)
            yr = rng.randint(1850, 2045)
            dist_id = f"{lang}_doc_{i + 80000:05d}"
            txt_dist = tpl["search_doc"].format(entity=other, attr=tpl["attr"], val=str(rng.randint(10, 999)), year=yr - 12)
            hits = [
                {"doc_id": dist_id, "title": other, "span": [0, len(txt_dist)], "text": txt_dist},
            ]
            turns.append(Turn("user", tpl["abstain_q"].format(entity=ent, year=yr)))
            turns.append(Turn("call", format_tool_call("search", query=f"{ent} {yr}", k=2)))
            turns.append(Turn("result", json.dumps(hits, ensure_ascii=False)))
            turns.append(Turn("assistant", tpl["abstain_ans"]))

        records.append({"source": f"ml-{lang}-tool", "turns": [{"role": t.role, "content": t.content} for t in turns]})
    return records


_DOC_ID_JSON_RE = re.compile(r'"doc_id"\s*:\s*"([^"]+)"')
_CITE_ID_RE = re.compile(r"<\|cite\|>([^<]+)<\|/cite\|>")


def _sample_diverse_doc_id(rng: random.Random, used: set[str]) -> str:
    """Sample a diverse alphanumeric doc_id so byte-level copy does not overfit to 'd0xx'."""
    for _ in range(32):
        bucket = rng.randint(0, 4)
        if bucket == 0:
            cand = f"d{rng.randint(1, 999):03d}"
        elif bucket == 1:
            cand = f"d{rng.randint(1000, 9999):04d}"
        elif bucket == 2:
            cand = f"doc_{rng.randint(1, 9999):04d}"
        elif bucket == 3:
            prefix = rng.choice(("p", "art", "ref", "src", "k"))
            cand = f"{prefix}{rng.randint(10, 9999)}"
        else:
            let = rng.choice("abcdefghjkmnpqrstuvwxyz")
            cand = f"{rng.choice(('id', 'sec', 'ch'))}_{let}{rng.randint(1, 999)}"
        if cand not in used:
            used.add(cand)
            return cand
    cand = f"d{rng.randint(10000, 99999)}"
    used.add(cand)
    return cand


def _randomize_record_doc_ids(raw_line: str, rng: random.Random, prob: float = 0.70) -> str:
    """Consistently remap all retrieved/cited doc_ids within a single JSONL trajectory."""
    if "doc_id" not in raw_line or rng.random() > prob:
        return raw_line
    obj = json.loads(raw_line)
    turns = obj.get("turns", [])
    old_ids: list[str] = []
    for t in turns:
        if t.get("role") == "result":
            for m in _DOC_ID_JSON_RE.finditer(t.get("content", "")):
                did = m.group(1)
                if did not in old_ids:
                    old_ids.append(did)
    if not old_ids:
        return raw_line
    used: set[str] = set()
    mapping = {old: _sample_diverse_doc_id(rng, used) for old in old_ids}
    # Replace longest IDs first so e.g. d01 doesn't partially match d010
    ordered = sorted(mapping.items(), key=lambda kv: -len(kv[0]))
    for t in turns:
        role = t.get("role")
        content = t.get("content", "")
        if role == "result":
            for old, new in ordered:
                content = content.replace(f'"doc_id": "{old}"', f'"doc_id": "{new}"')
                content = content.replace(f'"doc_id":"{old}"', f'"doc_id":"{new}"')
            t["content"] = content
        elif role in ("assistant", "think"):
            for old, new in ordered:
                content = content.replace(f"{CITE_START}{old}{CITE_END}", f"{CITE_START}{new}{CITE_END}")
                content = re.sub(rf"\b{re.escape(old)}\b", new, content)
            t["content"] = content
    return json.dumps(obj, ensure_ascii=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Phase 5.3B multilingual + Phase 5 SFT JSONL.")
    parser.add_argument("--per-lang", type=int, default=2000, help="Localized tool/DSL/RAG trajectories per language")
    parser.add_argument("--seed", type=int, default=5301)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory (defaults to data/phase5_byte/sft)",
    )
    parser.add_argument(
        "--randomize-doc-ids",
        action="store_true",
        help="Remap 70%% of retrieval doc_ids across diverse formats (d001, d1042, doc_0042, p817, ...) for copy generalization",
    )
    parser.add_argument(
        "--polish-upsample",
        action="store_true",
        help="Add 1x extra copy of dsl-logic* and localized multilingual trajectories for Stage 2 polish",
    )
    args = parser.parse_args()

    paths = load_local_paths()
    src_tr = paths.data_dir / "phase5" / "sft" / "train.jsonl"
    src_va = paths.data_dir / "phase5" / "sft" / "val.jsonl"
    out_dir = args.out_dir or (paths.data_dir / "phase5_byte" / "sft")
    out_dir.mkdir(parents=True, exist_ok=True)

    with src_tr.open("r", encoding="utf-8") as f_tr:
        train_lines = [ln.rstrip("\r\n") for ln in f_tr if ln.strip()]
    with src_va.open("r", encoding="utf-8") as f_va:
        val_lines = [ln.rstrip("\r\n") for ln in f_va if ln.strip()]
    print(f"Loaded Phase 5 base: train={len(train_lines):,}, val={len(val_lines):,}", flush=True)

    ml_train: list[str] = []
    ml_val: list[str] = []
    for idx, lang in enumerate(sorted(_LANG_TEMPLATES)):
        recs = _generate_lang_records(lang, args.per_lang + 50, seed=args.seed + idx * 100)
        rng = random.Random(args.seed + idx)
        rng.shuffle(recs)
        ml_val.extend(json.dumps(r, ensure_ascii=False) for r in recs[:50])
        ml_train.extend(json.dumps(r, ensure_ascii=False) for r in recs[50:])
        print(f"  Generated {lang:4s}: {len(recs)-50:,} train + 50 val localized tool/DSL/RAG trajectories", flush=True)

    if args.polish_upsample:
        logic_extra = [ln for ln in train_lines if '"dsl-logic' in ln]
        all_train = train_lines + logic_extra + ml_train + ml_train
        print(
            f"  Polish upsample: +{len(logic_extra):,} dsl-logic + {len(ml_train):,} localized trajectories",
            flush=True,
        )
    else:
        all_train = train_lines + ml_train
    all_val = val_lines + ml_val

    if args.randomize_doc_ids:
        rng_tr = random.Random(args.seed + 777)
        rng_va = random.Random(args.seed + 888)
        all_train = [_randomize_record_doc_ids(ln, rng_tr, prob=0.70) for ln in all_train]
        all_val = [_randomize_record_doc_ids(ln, rng_va, prob=0.70) for ln in all_val]
        print("  Applied 70% diverse doc_id remapping across train & val retrieval trajectories.", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(all_train)
    rng.shuffle(all_val)

    (out_dir / "train.jsonl").write_text("\n".join(all_train) + "\n", encoding="utf-8")
    (out_dir / "val.jsonl").write_text("\n".join(all_val) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir}: train={len(all_train):,}, val={len(all_val):,}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
