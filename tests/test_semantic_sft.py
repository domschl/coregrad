"""Unit tests for verifier-gated semantic teacher SFT generation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from pyrenoia.tools.protocol import Turn

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "generate_semantic_sft.py"
_SPEC = importlib.util.spec_from_file_location("generate_semantic_sft", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_eval_blacklist_filters_titles_and_concepts() -> None:
    assert _MOD.is_blacklisted_text("Where was Marie Curie born?")
    assert _MOD.is_blacklisted_text("When did Apollo 11 land on the Moon?")
    assert _MOD.is_blacklisted_text("Explain how a binary search works.")
    assert _MOD.is_blacklisted_text("What is a stack in CS?")
    assert not _MOD.is_blacklisted_text("Explain how a priority queue heap works.", include_concepts=False)
    assert not _MOD.is_blacklisted_text("When was Ada Byron's contemporary Charles Babbage born?")
    assert not _MOD.is_blacklisted_text("How does a B-tree database index balance pages?")


def test_query_cleanliness_verifier() -> None:
    q = "Where was Nikola Tesla born and what did he invent?"
    assert _MOD.is_clean_search_query("Nikola Tesla", q)
    assert _MOD.is_clean_search_query("Nikola Tesla invention", q)
    # Reject hidden-word leak not in question
    assert not _MOD.is_clean_search_query("Nikola Tesla Smiljan Croatia", q)
    # Reject overly long or punctuation-dirty queries
    assert not _MOD.is_clean_search_query("Nikola Tesla born invent electricity alternating current", q, max_words=5)
    assert not _MOD.is_clean_search_query('Nikola "Tesla"', q)


def test_word_math_multi_step_dsl_verifier() -> None:
    good = {
        "question": "A coat costs $120. It is discounted by 20%, then 10% tax is added. What is the final price?",
        "steps": [
            {"think": "Find the 20% discount amount.", "expr": "120 * 20 / 100"},
            {"think": "Subtract the discount from $120.", "expr": "120 - 24"},
            {"think": "Add 10% sales tax to the discounted price.", "expr": "96 * 1.10"},
        ],
        "answer": "After the 20% discount and 10% tax, the final price is $105.6.",
    }
    rec = _MOD._verify_word_math(good)
    assert rec is not None
    assert rec["source"] == "v3_word_math_direct"
    assert any(t["role"] == "call" and "calc(" in t["content"] for t in rec["turns"])

    # Reject wrong answer
    bad_ans = dict(good, answer="The final price is $99.")
    assert _MOD._verify_word_math(bad_ans) is None

    # Reject unsafe/invalid DSL
    bad_dsl = dict(good, steps=[{"think": "x", "expr": "__import__('os').system('ls')"}])
    assert _MOD._verify_word_math(bad_dsl) is None

    # Reject Wikipedia/search leakage in word math
    bad_wiki = dict(good, question="According to Wikipedia, what is 20% of 120?")
    assert _MOD._verify_word_math(bad_wiki) is None


def test_citation_auditor() -> None:
    valid_turns = [
        Turn("result", '[{"doc_id": "w012345", "title": "Tesla", "text": "..."}]'),
        Turn("assistant", "Nikola Tesla was born in 1856 <|cite|>w012345<|/cite|>."),
    ]
    assert _MOD.audit_trajectory_citations(valid_turns)

    halluc_turns = [
        Turn("result", '[{"doc_id": "w012345", "title": "Tesla", "text": "..."}]'),
        Turn("assistant", "Nikola Tesla was born in 1856 <|cite|>w999999<|/cite|>."),
    ]
    assert not _MOD.audit_trajectory_citations(halluc_turns)
