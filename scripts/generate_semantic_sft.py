#!/usr/bin/env python3
"""Verifier-gated local-LLM teacher generator for Plan 002 Stage 2.5 (v3_semantic SFT).

Connects to a local OpenAI-compatible llama-server endpoint (default http://127.0.0.1:8089)
and generates 6 categories of grounded, multi-step semantic reasoning trajectories:
  1. wiki_1hop_multipart  (5,000): 1- & 2-part factual synthesis over 209k Simple Wikipedia leads.
  2. wiki_multihop_calc   (5,000): 1-doc & 2-doc read-Wikipedia-then-calc() over live FTS5 hits.
  3. hotpot_drop_semantic (3,500): Rewritten HotpotQA 2-hop & DROP read+calc trajectories.
  4. word_math_direct     (3,000): Self-contained multi-step word math (calc() only, zero search).
  5. abstain_entity_clean (2,500): Entity-matched anti-fantasy abstention traps on live Wikipedia.
  6. conceptual_qa_direct (2,500): Crisp analytical STEM/CS/science Q&A (zero tools).

Every generated item is deterministically verified against live SQLite FTS5 / InMemoryBM25,
safe_dsl execution, citation existence, query cleanliness, and eval-benchmark blacklists.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sqlite3
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from pyrenoia.config import load_local_paths
from pyrenoia.synthetic.public_tools import _random_doc_id, load_cached_public_tool_files
from pyrenoia.tools.dsl import DSLError, safe_dsl
from pyrenoia.tools.protocol import DEFAULT_SYSTEM_PROMPT, Turn, extract_citations, format_tool_call
from pyrenoia.tools.retriever import Document, HybridMarkdownIndex, InMemoryBM25Retriever, SearchHit

# All entities, titles, and CS concepts tested in scripts/eval_real_research.py are strictly
# excluded from source sampling, questions, and answers to guarantee zero benchmark leakage.
EVAL_BLACKLIST_TITLES: frozenset[str] = frozenset(
    {
        "marie curie",
        "albert einstein",
        "world wide web",
        "tim berners-lee",
        "switzerland",
        "bern",
        "berne",
        "mount everest",
        "apollo 11",
        "neil armstrong",
        "charles darwin",
        "isaac newton",
        "william shakespeare",
        "penicillin",
        "alexander fleming",
        "nile",
        "alan turing",
        "world war ii",
        "second world war",
        "ada lovelace",
        "french revolution",
        "world war i",
        "first world war",
        "eiffel tower",
        "fifa world cup",
        "mars",
        "vibranium",
        "new atlantis",
    }
)

EVAL_BLACKLIST_CONCEPTS: frozenset[str] = frozenset(
    {
        "hash table",
        "hashtable",
        "stack",
        "queue",
        "recursion",
        "recursive",
        "binary search",
    }
)

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_YEAR_RE = re.compile(r"\b(1[4-9]\d{2}|20[0-2]\d)\b")
_ABSTAIN_PHRASES: tuple[str, ...] = (
    "could not find",
    "cannot find",
    "can't find",
    "does not mention",
    "do not mention",
    "doesn't mention",
    "don't mention",
    "not mentioned",
    "no mention",
    "not contain",
    "does not contain",
    "do not contain",
    "not enough information",
    "insufficient information",
    "unable to answer",
    "cannot answer",
    "no information",
)

_CONCEPT_DOMAINS: tuple[tuple[str, str], ...] = (
    ("algorithms and data structures", "linked list, dynamic array, heap, priority queue, graph traversal, BFS, DFS, trie, B-tree, sorting, memoization, dynamic programming, big-O complexity"),
    ("operating systems and systems", "virtual memory, paging, thread vs process, mutex, deadlock, system call, CPU cache, pipe, socket, TCP vs UDP"),
    ("databases and compilers", "B-tree index, ACID transaction, normalization, query planner, lexical analysis, AST, garbage collection, JIT compilation"),
    ("physics and thermodynamics", "Newton's second law, conservation of momentum, entropy, Ohm's law, Faraday's law, Doppler effect, refraction, kinetic vs potential energy"),
    ("chemistry and biology", "covalent vs ionic bond, pH scale, catalyst, osmosis, cellular respiration, photosynthesis, DNA transcription, enzyme kinetics"),
    ("mathematics and probability", "Bayes' theorem, standard deviation, eigenvalues, derivative, integral, prime factorization, modular arithmetic, conditional probability"),
    ("economics and earth science", "opportunity cost, inflation, supply and demand, compound interest, plate tectonics, greenhouse effect, water cycle, carbon cycle"),
)

_WORD_MATH_ARCHETYPES: tuple[str, ...] = (
    "percentage calculation (e.g., 'What is 18% of 450?' or tip/commission percentage)",
    "sequential discount followed by sales tax on a retail item",
    "splitting a shared restaurant/travel bill plus individual items among friends",
    "average speed, distance, and travel time (with decimals like 1.5, 2.5, 3.5 hours)",
    "explicit formula evaluation where the formula and all variable values are stated in the question",
    "comparing the areas or perimeters of two rectangles, triangles, or rooms",
    "multi-step unit pricing, bulk savings, or hourly wage with overtime",
)


def is_blacklisted_text(text: str, *, include_concepts: bool = True) -> bool:
    """Return True if text mentions any blacklisted eval title or CS concept."""
    low = text.lower()
    for term in EVAL_BLACKLIST_TITLES:
        if re.search(rf"\b{re.escape(term)}\b", low):
            return True
    if include_concepts:
        for term in EVAL_BLACKLIST_CONCEPTS:
            if re.search(rf"\b{re.escape(term)}\b", low):
                return True
    return False


def is_clean_search_query(query: str, allowed_context: str, *, max_words: int = 6) -> bool:
    """Verify query is concise, punctuation-clean, and grounded in allowed_context without hidden leaks."""
    q = query.strip()
    if not q or len(q) > 72 or "\n" in q or '"' in q or "'" in q and len(q) > 50:
        return False
    words = _WORD_RE.findall(q)
    if not (1 <= len(words) <= max_words):
        return False
    ctx_words = [w.lower() for w in _WORD_RE.findall(allowed_context)]
    ctx_set = set(ctx_words)
    for w in words:
        wl = w.lower()
        if len(wl) <= 2 or wl in ctx_set:
            continue
        # Allow minor morphological variants (e.g., invent/invented, France/French) via 4-char prefix
        if len(wl) >= 4 and any(cw.startswith(wl[:4]) or wl.startswith(cw[:4]) for cw in ctx_words if len(cw) >= 4):
            continue
        return False
    return True


def format_num_variants(val_str: str) -> tuple[str, ...]:
    """Return acceptable string representations for a safe_dsl numeric output."""
    v = val_str.strip()
    out = [v]
    try:
        f = float(v)
        if abs(f - round(f)) < 1e-6:
            rounded = round(f)
            i_str = str(rounded)
            if i_str not in out:
                out.append(i_str)
            out.append(f"{rounded:,}")
        else:
            out.append(f"{f:.2f}".rstrip("0").rstrip("."))
            out.append(f"{f:.2f}")
    except ValueError:
        pass
    return tuple(dict.fromkeys(out))


def answer_contains_number(answer: str, val_str: str) -> bool:
    """Check whether answer clearly states the computed numeric result."""
    ans_clean = answer.replace(",", "")
    for v in format_num_variants(val_str):
        v_clean = v.replace(",", "")
        if re.search(rf"(?<![0-9.]){re.escape(v_clean)}(?!(?:\.[0-9])|[0-9])", ans_clean):
            return True
    return False


def audit_trajectory_citations(turns: list[Turn]) -> bool:
    """Ensure every <|cite|>doc_id<|/cite|> in assistant turns appeared in prior tool results."""
    seen_results = ""
    for t in turns:
        if t.role == "result":
            seen_results += " " + t.content
        elif t.role == "assistant":
            for cid in extract_citations(t.content):
                if cid not in seen_results:
                    return False
    return True


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw LLM output, tolerating markdown code fences."""
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    start = txt.find("{")
    end = txt.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(txt[start : end + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


class TeacherClient:
    """Minimal OpenAI-compatible HTTP client for local llama-server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8089", timeout: float = 90.0) -> None:
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.timeout = timeout

    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.7,
        max_tokens: int = 512,
    ) -> dict[str, Any] | None:
        payload = {
            "model": "local-teacher",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return None
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return None
        return _extract_json_object(str(content))


def _load_wiki_pool(db_path: Path, *, seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Load clean, non-blacklisted Simple Wikipedia lead articles from SQLite."""
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute("SELECT doc_id, title, text FROM docs").fetchall()
    conn.close()
    general: list[dict[str, str]] = []
    numeric_1yr: list[dict[str, str]] = []
    numeric_2yr: list[dict[str, str]] = []
    for doc_id, title, text in rows:
        t = str(title).strip()
        txt = str(text).strip()
        if not t or not (280 <= len(txt) <= 1200):
            continue
        if "(" in t or t.lower().startswith(("list of ", "index of ")):
            continue
        if is_blacklisted_text(t) or is_blacklisted_text(txt, include_concepts=False):
            continue
        item = {"doc_id": str(doc_id), "title": t, "text": txt}
        general.append(item)
        years = set(_YEAR_RE.findall(txt))
        if len(years) >= 1:
            numeric_1yr.append(item)
        if len(years) >= 2:
            numeric_2yr.append(item)
    rng = random.Random(seed)
    rng.shuffle(general)
    rng.shuffle(numeric_1yr)
    rng.shuffle(numeric_2yr)
    return general, numeric_1yr, numeric_2yr


def _turns_record(source: str, turns: list[Turn]) -> dict[str, object]:
    return {"source": source, "turns": [{"role": t.role, "content": t.content} for t in turns]}


def _load_cache_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for ln in f if ln.strip())


def _hits_json(hits: list[SearchHit]) -> str:
    return json.dumps([h.to_compact_dict() for h in hits], ensure_ascii=False)


# ---------------------------------------------------------------------------
# Category 1: wiki_1hop_multipart
# ---------------------------------------------------------------------------
def _prompt_wiki_1hop(item: dict[str, str], two_part: bool) -> tuple[str, str]:
    sys_p = (
        "You create high-quality encyclopedia RAG training data. Return STRICT JSON only. "
        "Never use markdown fences. Ground every fact strictly in the provided passage."
    )
    kind = (
        "a natural TWO-PART factual question asking two distinct facts clearly stated in the passage"
        if two_part
        else "a natural factual question clearly answered by the passage"
    )
    usr_p = (
        f"Article doc_id: {item['doc_id']}\n"
        f"Title: {item['title']}\n"
        f"Passage: {item['text']}\n\n"
        f"Write {kind}. The question MUST explicitly name the subject (no ambiguous 'it'/'he').\n"
        f"Return JSON with keys:\n"
        f"- question: string naming '{item['title']}'\n"
        f"- query: clean 1-5 word entity search query equal to '{item['title']}' (or its core proper noun) derived ONLY from words in your question (never include 'according', 'wikipedia', or punctuation)\n"
        f"- think: 1-2 causal sentences explaining what {item['doc_id']} states for each part of the question\n"
        f"- answer: fluent 1-3 sentence synthesis answering ALL parts of the question, ending or inline-citing <|cite|>{item['doc_id']}<|/cite|>. Do NOT use 'X — sentence' copy-paste format."
    )
    return sys_p, usr_p


def _verify_wiki_1hop(
    item: dict[str, str], obj: dict[str, Any], index: HybridMarkdownIndex
) -> dict[str, object] | None:
    q = str(obj.get("question", "")).strip()
    query = str(obj.get("query", "")).strip()
    think = str(obj.get("think", "")).strip()
    ans = str(obj.get("answer", "")).strip()
    if not q or not think or len(ans) < 40 or " — " in ans[:60]:
        return None
    if is_blacklisted_text(q) or is_blacklisted_text(ans):
        return None
    if not is_clean_search_query(query, q, max_words=5):
        return None
    hits = index.search(query, k=3)
    hit_ids = {h.doc_id for h in hits}
    if item["doc_id"] not in hit_ids:
        return None
    cites = extract_citations(ans)
    if item["doc_id"] not in cites or any(c not in hit_ids for c in cites):
        return None
    turns = [
        Turn("system", DEFAULT_SYSTEM_PROMPT),
        Turn("user", q),
        Turn("think", f"Search the encyclopedia for {query}."),
        Turn("call", format_tool_call("search", query=query, k=3)),
        Turn("result", _hits_json(hits)),
        Turn("think", think),
        Turn("assistant", ans),
    ]
    if not audit_trajectory_citations(turns):
        return None
    return _turns_record("v3_wiki_1hop_multipart", turns)


# ---------------------------------------------------------------------------
# Category 2: wiki_multihop_calc (1-doc + 2-doc)
# ---------------------------------------------------------------------------
def _prompt_wiki_calc_1doc(item: dict[str, str]) -> tuple[str, str]:
    sys_p = (
        "You create grounded read-then-calculate RAG training data. Return STRICT JSON only. "
        "Every number in calc_expr MUST come verbatim from the passage."
    )
    usr_p = (
        f"Article doc_id: {item['doc_id']}\n"
        f"Title: {item['title']}\n"
        f"Passage: {item['text']}\n\n"
        f"Write a natural question asking to compute a difference, span, age, or sum using two explicit years/numbers in this passage.\n"
        f"Return JSON with keys:\n"
        f"- question: self-contained question explicitly naming {item['title']} without leaking the years/numbers\n"
        f"- query: MUST be ONLY the entity name '{item['title']}' (do NOT include generic words like 'age', 'years', 'duration', or 'span')\n"
        f"- think_pre_calc: 1-2 sentences citing {item['doc_id']}, quoting the two extracted numbers, and stating the arithmetic expression (do NOT state the result)\n"
        f"- calc_expr: pure numeric Python arithmetic expression using only numbers from the passage (e.g. '2014 - 1963')\n"
        f"- answer_template: fluent 1-2 sentence answer using literal placeholder '{{RESULT}}' for the computed number and MUST include exact tag <|cite|>{item['doc_id']}<|/cite|>"
    )
    return sys_p, usr_p


def _verify_wiki_calc_1doc(
    item: dict[str, str], obj: dict[str, Any], index: HybridMarkdownIndex
) -> dict[str, object] | None:
    q = str(obj.get("question", "")).strip()
    query = str(obj.get("query", "")).strip()
    think_pc = str(obj.get("think_pre_calc", "")).strip()
    expr = str(obj.get("calc_expr", "")).strip()
    ans_tpl = str(obj.get("answer_template") or obj.get("answer") or "").strip()
    if not q or not think_pc or not expr or len(ans_tpl) < 25:
        return None
    if "=" in expr or ";" in expr:
        return None
    if is_blacklisted_text(q):
        return None
    if not is_clean_search_query(query, q, max_words=5):
        return None
    try:
        val = safe_dsl(expr)
    except (DSLError, ValueError, TypeError, ArithmeticError, OverflowError):
        return None
    ans = ans_tpl.replace("{RESULT}", val)
    if is_blacklisted_text(ans) or not answer_contains_number(ans, val):
        return None
    hits = index.search(query, k=3)
    hit_ids = {h.doc_id for h in hits}
    if item["doc_id"] not in hit_ids:
        return None
    cites = extract_citations(ans)
    if item["doc_id"] not in cites or any(c not in hit_ids for c in cites):
        return None
    turns = [
        Turn("system", DEFAULT_SYSTEM_PROMPT),
        Turn("user", q),
        Turn("think", f"Look up {query} to find the required figures."),
        Turn("call", format_tool_call("search", query=query, k=3)),
        Turn("result", _hits_json(hits)),
        Turn("think", think_pc),
        Turn("call", format_tool_call("calc", expr=expr)),
        Turn("result", val),
        Turn("think", f"The calculation gives {val}. State the answer clearly with citation {item['doc_id']}."),
        Turn("assistant", ans),
    ]
    return _turns_record("v3_wiki_calc_1doc", turns) if audit_trajectory_citations(turns) else None


def _prompt_wiki_calc_2doc(item_a: dict[str, str], item_b: dict[str, str]) -> tuple[str, str]:
    sys_p = (
        "You create multi-hop read-two-articles-then-calculate RAG data. Return STRICT JSON only. "
        "Every number in calc_expr MUST appear verbatim in Passage A or Passage B."
    )
    usr_p = (
        f"Article A ({item_a['doc_id']}): {item_a['title']}\nPassage A: {item_a['text']}\n\n"
        f"Article B ({item_b['doc_id']}): {item_b['title']}\nPassage B: {item_b['text']}\n\n"
        f"Write a natural question comparing or subtracting a year/number from Article A and a year/number from Article B "
        f"(for example, how many years apart two events, births, or openings occurred). Name BOTH subjects in the question.\n"
        f"Return JSON with keys:\n"
        f"- question: string naming BOTH '{item_a['title']}' and '{item_b['title']}'\n"
        f"- query_a: entity query equal to '{item_a['title']}' (or its core name from Question)\n"
        f"- think_a: 1 sentence noting what {item_a['doc_id']} gives and that we still need to search for {item_b['title']}\n"
        f"- query_b: entity query equal to '{item_b['title']}' (or its core name from Question, different from query_a)\n"
        f"- think_b: 1-2 sentences combining the numbers from {item_a['doc_id']} and {item_b['doc_id']} and stating the arithmetic (do NOT state the final result)\n"
        f"- calc_expr: pure numeric arithmetic expression (e.g. '1969 - 1945', NO '=' or ';')\n"
        f"- answer_template: fluent 1-2 sentence answer using literal placeholder '{{RESULT}}' for the computed number and citing BOTH <|cite|>{item_a['doc_id']}<|/cite|> and <|cite|>{item_b['doc_id']}<|/cite|>."
    )
    return sys_p, usr_p


def _verify_wiki_calc_2doc(
    item_a: dict[str, str], item_b: dict[str, str], obj: dict[str, Any], index: HybridMarkdownIndex
) -> dict[str, object] | None:
    q = str(obj.get("question", "")).strip()
    qa = str(obj.get("query_a", "")).strip()
    ta = str(obj.get("think_a", "")).strip()
    qb = str(obj.get("query_b", "")).strip()
    tb = str(obj.get("think_b", "")).strip()
    expr = str(obj.get("calc_expr", "")).strip()
    ans_tpl = str(obj.get("answer_template") or obj.get("answer") or "").strip()
    if not all([q, qa, ta, qb, tb, expr]) or len(ans_tpl) < 30 or qa.lower() == qb.lower():
        return None
    if "=" in expr or ";" in expr or is_blacklisted_text(q):
        return None
    if not is_clean_search_query(qa, q, max_words=5) or not is_clean_search_query(qb, q, max_words=5):
        return None
    try:
        val = safe_dsl(expr)
    except (DSLError, ValueError, TypeError, ArithmeticError, OverflowError):
        return None
    ans = ans_tpl.replace("{RESULT}", val)
    if is_blacklisted_text(ans) or not answer_contains_number(ans, val):
        return None
    hits_a = index.search(qa, k=3)
    hits_b = index.search(qb, k=3)
    ids_a = {h.doc_id for h in hits_a}
    ids_b = {h.doc_id for h in hits_b}
    if item_a["doc_id"] not in ids_a or item_b["doc_id"] not in ids_b:
        return None
    cites = set(extract_citations(ans))
    all_hits = ids_a | ids_b
    if item_a["doc_id"] not in cites or item_b["doc_id"] not in cites or not cites.issubset(all_hits):
        return None
    turns = [
        Turn("system", DEFAULT_SYSTEM_PROMPT),
        Turn("user", q),
        Turn("think", f"First search for {qa}."),
        Turn("call", format_tool_call("search", query=qa, k=3)),
        Turn("result", _hits_json(hits_a)),
        Turn("think", ta),
        Turn("call", format_tool_call("search", query=qb, k=3)),
        Turn("result", _hits_json(hits_b)),
        Turn("think", tb),
        Turn("call", format_tool_call("calc", expr=expr)),
        Turn("result", val),
        Turn("think", f"The calculation gives {val}. Synthesize the answer citing {item_a['doc_id']} and {item_b['doc_id']}."),
        Turn("assistant", ans),
    ]
    return _turns_record("v3_wiki_calc_2doc", turns) if audit_trajectory_citations(turns) else None


# ---------------------------------------------------------------------------
# Category 3: hotpot_drop_semantic
# ---------------------------------------------------------------------------
def _prepare_hotpot_items(files: list[Path], limit: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    raw_rows: list[dict[str, Any]] = []
    for f in files:
        pf = pq.ParquetFile(f)
        raw_rows.extend(pf.read(columns=["question", "answer", "supporting_facts", "context"]).to_pylist())
        if len(raw_rows) >= limit * 4:
            break
    rng.shuffle(raw_rows)
    out: list[dict[str, Any]] = []
    for row in raw_rows:
        q = str(row.get("question", "")).strip()
        ans = str(row.get("answer", "")).strip()
        if not q or not ans or is_blacklisted_text(q) or is_blacklisted_text(ans):
            continue
        ctx = row.get("context") or {}
        sf = row.get("supporting_facts") or {}
        titles = ctx.get("title") or []
        sents = ctx.get("sentences") or []
        sf_titles = list(dict.fromkeys(str(t).strip() for t in (sf.get("title") or []) if str(t).strip()))
        if len(sf_titles) < 1 or not titles:
            continue
        docs: list[Document] = []
        gold_docs: list[dict[str, str]] = []
        used: set[str] = set()
        for t, s_list in zip(titles, sents, strict=False):
            ts = str(t).strip()
            txt = " ".join(str(s).strip() for s in s_list if str(s).strip())[:1000]
            if not ts or not txt or is_blacklisted_text(ts):
                continue
            did = _random_doc_id(rng)
            while did in used:
                did = _random_doc_id(rng)
            used.add(did)
            docs.append(Document(doc_id=did, title=ts, text=txt, source="wikipedia"))
            if ts in sf_titles:
                gold_docs.append({"doc_id": did, "title": ts, "text": txt})
        if len(gold_docs) != len(sf_titles) or len(docs) < 3:
            continue
        out.append({"kind": "hotpot", "question": q, "gold_answer": ans, "docs": docs, "gold_docs": gold_docs})
        if len(out) >= limit:
            break
    return out


def _prepare_drop_items(files: list[Path], limit: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    raw_rows: list[dict[str, Any]] = []
    for f in files:
        pf = pq.ParquetFile(f)
        raw_rows.extend(pf.read(columns=["section_id", "passage", "question", "answers_spans"]).to_pylist())
        if len(raw_rows) >= limit * 4:
            break
    by_sec: dict[str, str] = {}
    for row in raw_rows:
        sec = str(row.get("section_id", "")).strip()
        pas = str(row.get("passage", "")).strip()
        if sec and 160 <= len(pas) <= 1200 and sec not in by_sec and not is_blacklisted_text(pas, include_concepts=False):
            by_sec[sec] = pas
    all_secs = list(by_sec.keys())
    rng.shuffle(raw_rows)
    out: list[dict[str, Any]] = []
    for row in raw_rows:
        sec = str(row.get("section_id", "")).strip()
        pas = str(row.get("passage", "")).strip()
        q = str(row.get("question", "")).strip()
        spans_obj = row.get("answers_spans") or {}
        spans = spans_obj.get("spans", []) if isinstance(spans_obj, dict) else []
        types = spans_obj.get("types", []) if isinstance(spans_obj, dict) else []
        if not sec or not (160 <= len(pas) <= 1200) or not q or not spans:
            continue
        ans = str(spans[0]).strip()
        ans_type = str(types[0]).strip() if types else "span"
        if not ans or len(ans) > 60 or is_blacklisted_text(q) or is_blacklisted_text(pas, include_concepts=False):
            continue
        # Ensure question is self-contained enough for search
        if len(_WORD_RE.findall(q)) < 5:
            continue
        did = _random_doc_id(rng)
        title = sec.replace("_", " ").title()
        docs = [Document(doc_id=did, title=title, text=pas, source="wikipedia")]
        used = {did}
        for _ in range(2):
            osec = rng.choice(all_secs)
            if osec == sec:
                continue
            odid = _random_doc_id(rng)
            while odid in used:
                odid = _random_doc_id(rng)
            used.add(odid)
            docs.append(Document(doc_id=odid, title=osec.replace("_", " ").title(), text=by_sec[osec][:750], source="wikipedia"))
        rng.shuffle(docs)
        out.append(
            {
                "kind": "drop",
                "question": q,
                "gold_answer": ans,
                "ans_type": ans_type,
                "docs": docs,
                "gold_doc": {"doc_id": did, "title": title, "text": pas},
            }
        )
        if len(out) >= limit:
            break
    return out


def _prompt_hotpot_drop(item: dict[str, Any]) -> tuple[str, str]:
    sys_p = "You create grounded RAG reasoning traces. Return STRICT JSON only."
    if item["kind"] == "hotpot":
        gtxt = "\n".join(f"[{g['doc_id']}] {g['title']}: {g['text']}" for g in item["gold_docs"])
        usr_p = (
            f"Question: {item['question']}\nExpected answer: {item['gold_answer']}\n"
            f"Gold passages:\n{gtxt}\n\n"
            f"Return JSON with:\n"
            f"- query_1: clean 2-5 word entity/topic search query derived ONLY from Question\n"
            f"- think_1: 1 sentence explaining what was found after search 1 and what bridge entity to search next (if 2 docs needed)\n"
            f"- query_2: clean 2-5 word entity query for the second article (from Question or Passage 1), or '' if 1 search suffices\n"
            f"- think_final: 1-2 causal sentences connecting the supporting facts\n"
            f"- answer: fluent 1-2 sentence answer including '{item['gold_answer']}' and valid <|cite|>doc_id<|/cite|> tags."
        )
    else:
        g = item["gold_doc"]
        usr_p = (
            f"Question: {item['question']}\nExpected answer ({item['ans_type']}): {item['gold_answer']}\n"
            f"Passage [{g['doc_id']}] {g['title']}: {g['text']}\n\n"
            f"Return JSON with:\n"
            f"- query: clean 2-5 word entity/topic search query derived ONLY from Question\n"
            f"- think_read: 1-2 sentences extracting the relevant facts/numbers from {g['doc_id']}\n"
            f"- calc_expr: pure numeric arithmetic expression (NO '=' or ';') producing {item['gold_answer']} if calculation is needed, else ''\n"
            f"- answer: fluent 1-2 sentence answer stating {item['gold_answer']} (or '{{RESULT}}' when calc_expr is non-empty) and citing <|cite|>{g['doc_id']}<|/cite|>."
        )
    return sys_p, usr_p


def _verify_hotpot_drop(item: dict[str, Any], obj: dict[str, Any]) -> dict[str, object] | None:
    ret = InMemoryBM25Retriever(item["docs"])
    if item["kind"] == "hotpot":
        q1 = str(obj.get("query_1", "")).strip()
        t1 = str(obj.get("think_1", "")).strip()
        q2 = str(obj.get("query_2", "")).strip()
        tf = str(obj.get("think_final", "")).strip()
        ans = str(obj.get("answer", "")).strip()
        if not q1 or not tf or len(ans) < 25:
            return None
        if not is_clean_search_query(q1, item["question"], max_words=6):
            return None
        hits1 = ret.search(q1, k=3)
        if not hits1:
            return None
        seen_ids = {h.doc_id for h in hits1}
        turns = [
            Turn("system", DEFAULT_SYSTEM_PROMPT),
            Turn("user", item["question"]),
            Turn("think", f"Search the documents for {q1}."),
            Turn("call", format_tool_call("search", query=q1, k=3)),
            Turn("result", _hits_json(hits1)),
        ]
        if q2 and q2.lower() != q1.lower():
            hop1_ctx = item["question"] + " " + " ".join(f"{h.title} {h.text}" for h in hits1)
            if not is_clean_search_query(q2, hop1_ctx, max_words=6):
                return None
            hits2 = ret.search(q2, k=3)
            if not hits2:
                return None
            seen_ids.update(h.doc_id for h in hits2)
            turns.extend(
                [
                    Turn("think", t1 or f"Now search for {q2}."),
                    Turn("call", format_tool_call("search", query=q2, k=3)),
                    Turn("result", _hits_json(hits2)),
                ]
            )
        gold_ids = {g["doc_id"] for g in item["gold_docs"]}
        if not gold_ids.issubset(seen_ids):
            return None
        cites = set(extract_citations(ans))
        if not cites or not cites.issubset(seen_ids) or item["gold_answer"].lower() not in ans.lower():
            return None
        turns.extend([Turn("think", tf), Turn("assistant", ans)])
        return _turns_record("v3_hotpot_semantic", turns) if audit_trajectory_citations(turns) else None

    q = str(obj.get("query", "")).strip()
    tr = str(obj.get("think_read", "")).strip()
    expr = str(obj.get("calc_expr", "")).strip()
    ans = str(obj.get("answer", "")).strip()
    if not q or not tr or len(ans) < 25 or not is_clean_search_query(q, item["question"], max_words=6):
        return None
    hits = ret.search(q, k=3)
    hit_ids = {h.doc_id for h in hits}
    gid = item["gold_doc"]["doc_id"]
    if gid not in hit_ids:
        return None
    cites = set(extract_citations(ans))
    if gid not in cites or not cites.issubset(hit_ids):
        return None
    turns = [
        Turn("system", DEFAULT_SYSTEM_PROMPT),
        Turn("user", item["question"]),
        Turn("think", f"Search the documents for {q}."),
        Turn("call", format_tool_call("search", query=q, k=3)),
        Turn("result", _hits_json(hits)),
        Turn("think", tr),
    ]
    if expr:
        if "=" in expr or ";" in expr:
            return None
        try:
            val = safe_dsl(expr)
        except (DSLError, ValueError, TypeError, ArithmeticError, OverflowError):
            return None
        ans = ans.replace("{RESULT}", val)
        if not answer_contains_number(ans, val):
            return None
        turns.extend(
            [
                Turn("call", format_tool_call("calc", expr=expr)),
                Turn("result", val),
                Turn("think", f"The calculation gives {val}."),
            ]
        )
    if item["gold_answer"].lower() not in ans.lower() and not answer_contains_number(ans, item["gold_answer"]):
        return None
    turns.append(Turn("assistant", ans))
    return _turns_record("v3_drop_semantic", turns) if audit_trajectory_citations(turns) else None


# ---------------------------------------------------------------------------
# Category 4: word_math_direct
# ---------------------------------------------------------------------------
def _prompt_word_math(archetype: str, seed_idx: int) -> tuple[str, str]:
    sys_p = (
        "You create self-contained everyday math training data for a calculator tool. "
        "Return STRICT JSON only. NEVER reference external documents or Wikipedia."
    )
    usr_p = (
        f"Seed #{seed_idx}. Create a realistic, varied word math problem in this style: {archetype}.\n"
        f"Every number and any formula needed MUST be explicitly inside 'question'.\n"
        f"Return JSON with keys:\n"
        f"- question: crisp self-contained math problem\n"
        f"- steps: list of 1 to 4 objects {{'think': 'brief step plan BEFORE seeing result (no answer leak)', 'expr': 'pure numeric math expr like 320 * 15 / 100 or solve(4*x - 7 - 25, x) -- NO variable assignments, NO =, NO ;'}}\n"
        f"- answer_template: 1-2 sentence final answer using literal placeholder '{{RESULT}}' where the final computed value goes (e.g. 'The final price is ${{RESULT}}.')."
    )
    return sys_p, usr_p


def _verify_word_math(obj: dict[str, Any]) -> dict[str, object] | None:
    q = str(obj.get("question", "")).strip()
    steps = obj.get("steps")
    ans_tpl = str(obj.get("answer_template") or obj.get("answer") or "").strip()
    if not q or not isinstance(steps, list) or not (1 <= len(steps) <= 4) or not ans_tpl:
        return None
    if is_blacklisted_text(q):
        return None
    if any(w in q.lower() for w in ("wikipedia", "according to the document", "retrieved")):
        return None
    turns: list[Turn] = [Turn("system", DEFAULT_SYSTEM_PROMPT), Turn("user", q)]
    last_val = ""
    for st in steps:
        if not isinstance(st, dict):
            return None
        th = str(st.get("think", "")).strip()
        ex = str(st.get("expr", "")).strip()
        if not th or not ex or "=" in ex or ";" in ex:
            return None
        try:
            val = safe_dsl(ex)
        except (DSLError, ValueError, TypeError, ArithmeticError, OverflowError):
            return None
        turns.append(Turn("think", th))
        turns.append(Turn("call", format_tool_call("calc", expr=ex)))
        turns.append(Turn("result", val))
        last_val = val
    ans = ans_tpl.replace("{RESULT}", last_val)
    if is_blacklisted_text(ans) or not answer_contains_number(ans, last_val):
        return None
    turns.append(Turn("think", f"The final calculated result is {last_val}."))
    turns.append(Turn("assistant", ans))
    return _turns_record("v3_word_math_direct", turns)


# ---------------------------------------------------------------------------
# Category 5: abstain_entity_clean
# ---------------------------------------------------------------------------
def _prompt_abstain(item: dict[str, str], style_idx: int) -> tuple[str, str]:
    sys_p = "You create unanswerable anti-fantasy RAG abstention examples. Return STRICT JSON only."
    trap_angle = (
        "anachronistic modern technology (smartphone, software, electric car, Nobel Prize before 1901)",
        "impossible physical/fictional attribute (exact boiling point in Kelvin of a city/person, favorite color, secret recipe)",
        "future event (2028-2035 championship, award, or construction project)",
    )[style_idx % 3]
    usr_p = (
        f"Article doc_id: {item['doc_id']}\nTitle: {item['title']}\nPassage: {item['text']}\n\n"
        f"Write a natural question about {item['title']} asking about {trap_angle} that is DEFINITELY NOT in the passage.\n"
        f"Return JSON with keys:\n"
        f"- question: string naming '{item['title']}'\n"
        f"- query: MUST be ONLY the entity name '{item['title']}' (do NOT include trap keywords like 'kelvin', 'iphone', 'nobel', 'renovation', or '2030' in query)\n"
        f"- forbidden_keywords: list of 2-3 lowercase words from the unanswerable topic (e.g. ['iphone', 'smartphone'])\n"
        f"- think: 1-2 sentences noting {item['doc_id']} covers {item['title']} but lacks any mention of the asked detail, so we must abstain\n"
        f"- answer: polite 1 sentence clearly stating the documents do not contain that information (NO citations)."
    )
    return sys_p, usr_p


def _verify_abstain(
    item: dict[str, str], obj: dict[str, Any], index: HybridMarkdownIndex
) -> dict[str, object] | None:
    q = str(obj.get("question", "")).strip()
    query = str(obj.get("query", "")).strip()
    fkws = obj.get("forbidden_keywords") or []
    think = str(obj.get("think", "")).strip()
    ans = str(obj.get("answer", "")).strip()
    if not q or not think or len(ans) < 25 or not isinstance(fkws, list) or len(fkws) < 1:
        return None
    if is_blacklisted_text(q) or is_blacklisted_text(ans) or extract_citations(ans):
        return None
    if not any(p in ans.lower() for p in _ABSTAIN_PHRASES):
        return None
    if not is_clean_search_query(query, q, max_words=5):
        return None
    hits = index.search(query, k=3)
    if item["doc_id"] not in {h.doc_id for h in hits}:
        return None
    all_hit_text = " ".join(f"{h.title} {h.text}" for h in hits).lower()
    if any(str(kw).strip().lower() in all_hit_text for kw in fkws if str(kw).strip()):
        return None
    turns = [
        Turn("system", DEFAULT_SYSTEM_PROMPT),
        Turn("user", q),
        Turn("think", f"Search the documents for {query}."),
        Turn("call", format_tool_call("search", query=query, k=3)),
        Turn("result", _hits_json(hits)),
        Turn("think", think),
        Turn("assistant", ans),
    ]
    return _turns_record("v3_abstain_entity_clean", turns)


# ---------------------------------------------------------------------------
# Category 6: conceptual_qa_direct
# ---------------------------------------------------------------------------
def _prompt_conceptual(domain: str, topics: str, seed_idx: int) -> tuple[str, str]:
    sys_p = (
        "You create crisp, accurate direct conceptual Q&A (no tools, no persona/roleplay). "
        "Return STRICT JSON only."
    )
    usr_p = (
        f"Seed #{seed_idx}. Domain: {domain}. Example topics: {topics}.\n"
        f"NEVER mention hash tables, stacks, queues, recursion, or binary search.\n"
        f"Write a clear conceptual question and a concise, accurate 2-4 sentence explanation.\n"
        f"Return JSON with keys:\n"
        f"- question: string\n"
        f"- answer: 2-4 crisp educational sentences (100-550 chars, zero tool tags, zero roleplay)."
    )
    return sys_p, usr_p


def _verify_conceptual(obj: dict[str, Any]) -> dict[str, object] | None:
    q = str(obj.get("question", "")).strip()
    ans = str(obj.get("answer", "")).strip()
    if not q or not (80 <= len(ans) <= 650):
        return None
    if "<|" in ans or "<|" in q or is_blacklisted_text(q) or is_blacklisted_text(ans):
        return None
    turns = [Turn("system", DEFAULT_SYSTEM_PROMPT), Turn("user", q), Turn("assistant", ans)]
    return _turns_record("v3_conceptual_qa_direct", turns)


# ---------------------------------------------------------------------------
# Parallel Generation Loop
# ---------------------------------------------------------------------------
def _run_category(
    name: str,
    target: int,
    out_path: Path,
    client: TeacherClient,
    workers: int,
    make_job: Any,
    verify_job: Any,
) -> tuple[int, int, int]:
    existing = _load_cache_count(out_path)
    if existing >= target:
        print(f"  [{name}] already has {existing:,}/{target:,} verified rows -> skip", flush=True)
        return existing, 0, 0

    needed = target - existing
    accepted = 0
    attempted = 0
    job_idx = existing * 3
    t0 = time.perf_counter()

    with out_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=workers) as pool:
        while accepted < needed and attempted < needed * 4:
            batch_n = min(workers * 3, (needed - accepted) * 2)
            futures = {}
            for _ in range(batch_n):
                job_idx += 1
                ctx_item, sys_p, usr_p = make_job(job_idx)
                fut = pool.submit(client.complete_json, sys_p, usr_p)
                futures[fut] = ctx_item

            for fut in as_completed(futures):
                attempted += 1
                obj = fut.result()
                if obj is None:
                    continue
                rec = verify_job(futures[fut], obj)
                if rec is not None:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    accepted += 1
                    if accepted >= needed:
                        break
            fout.flush()
            if attempted % max(workers * 6, 40) < batch_n or accepted >= needed:
                rate = accepted / max(time.perf_counter() - t0, 1e-3)
                print(
                    f"  [{name}] +{accepted:,}/{needed:,} (total {existing + accepted:,}/{target:,}, "
                    f"accept={100.0 * accepted / max(attempted, 1):.1f}%, {rate:.1f} row/s)",
                    flush=True,
                )
    return existing + accepted, accepted, attempted


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate verifier-gated semantic SFT via local llama-server.")
    parser.add_argument("--server-url", type=str, default="http://127.0.0.1:8089")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--pilot", type=int, default=0, help="Run N items per category into a fresh pilot dir")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=2501)
    parser.add_argument("--n-wiki-1hop", type=int, default=5000)
    parser.add_argument("--n-wiki-calc-1doc", type=int, default=2500)
    parser.add_argument("--n-wiki-calc-2doc", type=int, default=2500)
    parser.add_argument("--n-hotpot-drop", type=int, default=3500)
    parser.add_argument("--n-word-math", type=int, default=3000)
    parser.add_argument("--n-abstain", type=int, default=2500)
    parser.add_argument("--n-conceptual", type=int, default=2500)
    args = parser.parse_args()

    paths = load_local_paths()
    base_dir = args.out_dir or (paths.data_dir / "phase5_en_rag_v3_semantic")
    cache_dir = base_dir / ("pilot_cache" if args.pilot > 0 else "teacher_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    index_dir = paths.data_dir / "index" / "simple_wiki_leads"
    print(f"Mounting SQLite FTS5 index at {index_dir} (BM25 only, zero VRAM)...", flush=True)
    index = HybridMarkdownIndex(index_dir, embedder=None)
    wiki_general, wiki_numeric_1yr, wiki_numeric_2yr = _load_wiki_pool(index_dir / "index.sqlite", seed=args.seed)
    print(
        f"Loaded {len(wiki_general):,} non-blacklisted Wikipedia leads "
        f"({len(wiki_numeric_1yr):,} >=1yr, {len(wiki_numeric_2yr):,} >=2yr).",
        flush=True,
    )

    cached = load_cached_public_tool_files()
    n_hotpot_target = args.pilot if args.pilot > 0 else 2000
    n_drop_target = args.pilot if args.pilot > 0 else 1500
    hotpot_pool = _prepare_hotpot_items(cached.get("rag-hotpotqa", []), limit=n_hotpot_target * 3, seed=args.seed + 1)
    drop_pool = _prepare_drop_items(cached.get("rag-drop", []), limit=n_drop_target * 3, seed=args.seed + 2)
    print(f"Prepared {len(hotpot_pool):,} HotpotQA & {len(drop_pool):,} DROP candidate pools.", flush=True)

    client = TeacherClient(args.server_url)
    targets = {
        "wiki_1hop_multipart": args.pilot or args.n_wiki_1hop,
        "wiki_calc_1doc": (args.pilot + 1) // 2 if args.pilot else args.n_wiki_calc_1doc,
        "wiki_calc_2doc": args.pilot // 2 if args.pilot else args.n_wiki_calc_2doc,
        "hotpot_drop_semantic": args.pilot or args.n_hotpot_drop,
        "word_math_direct": args.pilot or args.n_word_math,
        "abstain_entity_clean": args.pilot or args.n_abstain,
        "conceptual_qa_direct": args.pilot or args.n_conceptual,
    }

    summary: dict[str, tuple[int, int, int]] = {}
    summary["wiki_1hop_multipart"] = _run_category(
        "wiki_1hop_multipart",
        targets["wiki_1hop_multipart"],
        cache_dir / "wiki_1hop_multipart.jsonl",
        client,
        args.workers,
        lambda idx: (
            item := wiki_general[idx % len(wiki_general)],
            *_prompt_wiki_1hop(item, two_part=(idx % 10 < 6)),
        ),
        lambda item, obj: _verify_wiki_1hop(item, obj, index),
    )

    summary["wiki_calc_1doc"] = _run_category(
        "wiki_calc_1doc",
        targets["wiki_calc_1doc"],
        cache_dir / "wiki_calc_1doc.jsonl",
        client,
        args.workers,
        lambda idx: (item := wiki_numeric_2yr[idx % len(wiki_numeric_2yr)], *_prompt_wiki_calc_1doc(item)),
        lambda item, obj: _verify_wiki_calc_1doc(item, obj, index),
    )

    if targets["wiki_calc_2doc"] > 0:
        summary["wiki_calc_2doc"] = _run_category(
            "wiki_calc_2doc",
            targets["wiki_calc_2doc"],
            cache_dir / "wiki_calc_2doc.jsonl",
            client,
            args.workers,
            lambda idx: (
                pair := (
                    wiki_numeric_1yr[(idx * 7) % len(wiki_numeric_1yr)],
                    wiki_numeric_1yr[(idx * 7 + 137) % len(wiki_numeric_1yr)],
                ),
                *_prompt_wiki_calc_2doc(pair[0], pair[1]),
            ),
            lambda pair, obj: _verify_wiki_calc_2doc(pair[0], pair[1], obj, index),
        )

    hd_pool = hotpot_pool + drop_pool
    rng_hd = random.Random(args.seed + 3)
    rng_hd.shuffle(hd_pool)
    summary["hotpot_drop_semantic"] = _run_category(
        "hotpot_drop_semantic",
        targets["hotpot_drop_semantic"],
        cache_dir / "hotpot_drop_semantic.jsonl",
        client,
        args.workers,
        lambda idx: (item := hd_pool[idx % len(hd_pool)], *_prompt_hotpot_drop(item)),
        lambda item, obj: _verify_hotpot_drop(item, obj),
    )

    summary["word_math_direct"] = _run_category(
        "word_math_direct",
        targets["word_math_direct"],
        cache_dir / "word_math_direct.jsonl",
        client,
        args.workers,
        lambda idx: (idx, *_prompt_word_math(_WORD_MATH_ARCHETYPES[idx % len(_WORD_MATH_ARCHETYPES)], idx)),
        lambda _idx, obj: _verify_word_math(obj),
    )

    summary["abstain_entity_clean"] = _run_category(
        "abstain_entity_clean",
        targets["abstain_entity_clean"],
        cache_dir / "abstain_entity_clean.jsonl",
        client,
        args.workers,
        lambda idx: (item := wiki_general[(idx * 11) % len(wiki_general)], *_prompt_abstain(item, idx)),
        lambda item, obj: _verify_abstain(item, obj, index),
    )

    summary["conceptual_qa_direct"] = _run_category(
        "conceptual_qa_direct",
        targets["conceptual_qa_direct"],
        cache_dir / "conceptual_qa_direct.jsonl",
        client,
        args.workers,
        lambda idx: (
            idx,
            *_prompt_conceptual(*_CONCEPT_DOMAINS[idx % len(_CONCEPT_DOMAINS)], idx),
        ),
        lambda _idx, obj: _verify_conceptual(obj),
    )

    index.close()
    print("\n=== Generation Summary ===", flush=True)
    for cat, (tot, acc, att) in summary.items():
        pct = f"{100.0 * acc / att:.1f}%" if att else "cached"
        print(f"  {cat:22s}: total={tot:5d} (+{acc:5d} / {att:5d}, accept={pct})", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
