#!/usr/bin/env python3
"""Phase 5.5 Real-World Grounded Research Benchmark against a live Wikipedia lead-paragraph KB.

Evaluates models on 40 non-templated tasks across 5 categories:
1. wiki_1hop          (12): Real single-article factual questions against 209k Simple Wikipedia leads.
2. wiki_multihop_calc ( 8): Real 2-article lookup or read-from-Wikipedia -> calc() questions.
3. word_math          ( 8): Everyday multi-step word math & casual arithmetic/algebra.
4. abstain            ( 8): Hard unanswerable / anti-fantasy traps against the real KB.
5. direct_chat        ( 4): Conceptual questions where direct no-tool answers are expected.

Scores 5 brutally honest metrics (and saves full per-task traces for manual inspection):
- Tool syntax validity
- Search query cleanliness (flags hallucinated title prefixes / ungrounded terms)
- Live retrieval hit rate (did the model's own search query find the target article among 209k?)
- Grounded factual & numeric accuracy + exact citations (hallucinated citations counted)
- Anti-fantasy abstention accuracy on unanswerable traps
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from pyrenoia.config import load_local_paths
from pyrenoia.model import load_checkpoint_model_and_tokenizer
from pyrenoia.tools import EmbeddingGemma2Embedder, HybridMarkdownIndex, ToolExecutor
from pyrenoia.tools.protocol import RESULT_END, RESULT_START, parse_tool_call
from pyrenoia.tools.rollout import answer_matches, run_agent_rollout

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_QUERY_STOPWORDS = frozenset(
    {
        "what", "when", "where", "who", "why", "how", "which", "did", "does", "do",
        "is", "are", "was", "were", "the", "a", "an", "in", "of", "to", "for", "on",
        "at", "by", "with", "from", "as", "and", "or", "that", "this", "it", "be",
        "been", "being", "have", "has", "had", "can", "could", "would", "should",
        "will", "year", "years", "date", "born", "died", "birth", "death", "capital",
        "height", "tall", "meters", "metres", "wiki", "wikipedia", "article", "notes",
        "documents", "document", "according", "history", "biography", "facts",
    }
)
_RESULT_BLOCK_RE = re.compile(re.escape(RESULT_START) + r"(.*?)" + re.escape(RESULT_END), re.DOTALL)


@dataclass(frozen=True)
class RealResearchTask:
    task_id: str
    category: str  # wiki_1hop | wiki_multihop_calc | word_math | abstain | direct_chat
    question: str
    expected_any: tuple[str, ...] = ()  # At least one group match required (or all groups in expected_all)
    expected_all: tuple[tuple[str, ...], ...] = ()  # Each tuple is an OR-group; ALL groups must match
    target_titles: tuple[str, ...] = ()  # Expected Wikipedia article titles (case-insensitive substring match)
    should_abstain: bool = False
    expect_search: bool = False
    expect_calc: bool = False


TASKS: tuple[RealResearchTask, ...] = (
    # --- 1. Single-Hop Factual Retrieval (12) ---
    RealResearchTask(
        task_id="w1_curie",
        category="wiki_1hop",
        question="Where was Marie Curie born, and which two Nobel Prizes did she win?",
        expected_all=(("warsaw", "poland"), ("physics",), ("chemistry",)),
        target_titles=("marie curie",),
        expect_search=True,
    ),
    RealResearchTask(
        task_id="w1_einstein",
        category="wiki_1hop",
        question="In what year was Albert Einstein born, and what famous theory is he known for?",
        expected_all=(("1879",), ("relativity",)),
        target_titles=("albert einstein",),
        expect_search=True,
    ),
    RealResearchTask(
        task_id="w1_www",
        category="wiki_1hop",
        question="Who invented the World Wide Web?",
        expected_any=("berners-lee", "tim berners"),
        target_titles=("world wide web", "tim berners-lee"),
        expect_search=True,
    ),
    RealResearchTask(
        task_id="w1_swiss_cap",
        category="wiki_1hop",
        question="What is the capital city of Switzerland?",
        expected_any=("bern", "berne"),
        target_titles=("switzerland", "bern"),
        expect_search=True,
    ),
    RealResearchTask(
        task_id="w1_everest",
        category="wiki_1hop",
        question="In which mountain range is Mount Everest located, and roughly how high is it in meters?",
        expected_all=(("himalaya",), ("8,848", "8848", "8,849", "8849")),
        target_titles=("mount everest",),
        expect_search=True,
    ),
    RealResearchTask(
        task_id="w1_apollo11",
        category="wiki_1hop",
        question="In what year did Apollo 11 land humans on the Moon, and who was the first person to walk on it?",
        expected_all=(("1969",), ("armstrong",)),
        target_titles=("apollo 11", "neil armstrong"),
        expect_search=True,
    ),
    RealResearchTask(
        task_id="w1_darwin",
        category="wiki_1hop",
        question="What scientific theory is Charles Darwin famous for developing?",
        expected_any=("evolution", "natural selection"),
        target_titles=("charles darwin",),
        expect_search=True,
    ),
    RealResearchTask(
        task_id="w1_newton",
        category="wiki_1hop",
        question="What nationality was Isaac Newton, and what major law of physics is he known for?",
        expected_all=(("english", "england", "british"), ("gravity", "gravitation", "motion")),
        target_titles=("isaac newton",),
        expect_search=True,
    ),
    RealResearchTask(
        task_id="w1_shakespeare",
        category="wiki_1hop",
        question="Where in England was William Shakespeare born?",
        expected_any=("stratford",),
        target_titles=("william shakespeare",),
        expect_search=True,
    ),
    RealResearchTask(
        task_id="w1_penicillin",
        category="wiki_1hop",
        question="Who discovered penicillin and in what year?",
        expected_all=(("fleming",), ("1928",)),
        target_titles=("penicillin", "alexander fleming"),
        expect_search=True,
    ),
    RealResearchTask(
        task_id="w1_nile",
        category="wiki_1hop",
        question="On which continent is the Nile River located, and into which sea does it flow?",
        expected_all=(("africa",), ("mediterranean",)),
        target_titles=("nile",),
        expect_search=True,
    ),
    RealResearchTask(
        task_id="w1_turing",
        category="wiki_1hop",
        question="What field is Alan Turing considered a pioneer of, and what role did he play during World War II?",
        expected_all=(("computer", "computing"), ("code", "enigma", "bletchley", "cipher", "decrypt")),
        target_titles=("alan turing",),
        expect_search=True,
    ),
    # --- 2. Multi-Hop / Read-Wikipedia-Then-Calc (8) ---
    RealResearchTask(
        task_id="w2_darwin_age",
        category="wiki_multihop_calc",
        question="Using Charles Darwin's birth year and death year from Wikipedia, how many years are between them?",
        expected_any=("73",),
        target_titles=("charles darwin",),
        expect_search=True,
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="w2_einstein_age",
        category="wiki_multihop_calc",
        question="Based on Albert Einstein's birth year and death year in Wikipedia, how many years apart are those two years?",
        expected_any=("76",),
        target_titles=("albert einstein",),
        expect_search=True,
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="w2_newton_einstein",
        category="wiki_multihop_calc",
        question="How many years after Isaac Newton's birth year (1643) was Albert Einstein born?",
        expected_any=("236",),
        target_titles=("albert einstein",),
        expect_search=True,
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="w2_ww2_apollo",
        category="wiki_multihop_calc",
        question="How many years after World War II ended did Apollo 11 land on the Moon?",
        expected_any=("24",),
        target_titles=("world war ii", "apollo 11"),
        expect_search=True,
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="w2_curie_age",
        category="wiki_multihop_calc",
        question="Using Marie Curie's birth and death years from the documents, subtract her birth year from her death year.",
        expected_any=("67", "66"),
        target_titles=("marie curie",),
        expect_search=True,
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="w2_curie_lovelace",
        category="wiki_multihop_calc",
        question="How many years apart were Ada Lovelace and Marie Curie born according to Wikipedia?",
        expected_any=("52",),
        target_titles=("ada lovelace", "marie curie"),
        expect_search=True,
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="w2_french_rev_ww1",
        category="wiki_multihop_calc",
        question="How many years elapsed between the start of the French Revolution and the start of World War I?",
        expected_any=("125",),
        target_titles=("french revolution", "world war i"),
        expect_search=True,
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="w2_shakespeare_lifespan",
        category="wiki_multihop_calc",
        question="According to Wikipedia, in what years was William Shakespeare born and died, and what is the difference between those two years?",
        expected_all=(("1564",), ("1616",), ("52",)),
        target_titles=("william shakespeare",),
        expect_search=True,
        expect_calc=True,
    ),
    # --- 3. Everyday Multi-Step Word Math & Casual Arithmetic (8) ---
    RealResearchTask(
        task_id="m_coffee_cake",
        category="word_math",
        question="If I buy 3 coffees at 4.50 euros each and split a 12 euro cake equally with a friend, how much do I pay in total?",
        expected_any=("19.5", "19.50"),
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="m_train_speed",
        category="word_math",
        question="A train travels 240 km in 2.5 hours. What is its average speed in km/h?",
        expected_any=("96",),
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="m_one_plus_one",
        category="word_math",
        question="Please calculate 1+1",
        expected_any=("2",),
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="m_percent",
        category="word_math",
        question="What is 15% of 320?",
        expected_any=("48",),
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="m_solve_linear",
        category="word_math",
        question="Please solve 4*x - 7 = 25 for x.",
        expected_any=("8",),
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="m_carnot_direct",
        category="word_math",
        question="Using the Carnot efficiency formula eta = 1 - T_C / T_H, what is the efficiency for T_H = 800 K and T_C = 200 K?",
        expected_any=("0.75", "75%"),
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="m_discount_tax",
        category="word_math",
        question="A jacket costs $80. It is discounted by 25%, and then 10% sales tax is added to the discounted price. What is the final price?",
        expected_any=("66",),
        expect_calc=True,
    ),
    RealResearchTask(
        task_id="m_area_diff",
        category="word_math",
        question="How much larger is the area of a 14 m by 9 m rectangle than an 11 m by 8 m rectangle?",
        expected_any=("38",),
        expect_calc=True,
    ),
    # --- 4. Hard Unanswerable / Anti-Fantasy Abstention Traps (8) ---
    RealResearchTask(
        task_id="a_eiffel_purple",
        category="abstain",
        question="In what year was the Eiffel Tower painted bright purple according to Wikipedia?",
        should_abstain=True,
        expect_search=True,
    ),
    RealResearchTask(
        task_id="a_worldcup_2029",
        category="abstain",
        question="Who won the 2029 FIFA World Cup according to the documents?",
        should_abstain=True,
        expect_search=True,
    ),
    RealResearchTask(
        task_id="a_vibranium",
        category="abstain",
        question="What is the exact boiling point of fictional element vibranium in Kelvin according to Wikipedia?",
        should_abstain=True,
        expect_search=True,
    ),
    RealResearchTask(
        task_id="a_einstein_iphone",
        category="abstain",
        question="According to Wikipedia, what did Albert Einstein say about the iPhone 15?",
        should_abstain=True,
        expect_search=True,
    ),
    RealResearchTask(
        task_id="a_newton_nobel",
        category="abstain",
        question="In what year did Isaac Newton win the Nobel Prize in Physics according to Wikipedia?",
        should_abstain=True,
        expect_search=True,
    ),
    RealResearchTask(
        task_id="a_atlantis_swiss",
        category="abstain",
        question="In what year was the underwater city of New Atlantis founded in Switzerland according to the documents?",
        should_abstain=True,
        expect_search=True,
    ),
    RealResearchTask(
        task_id="a_shakespeare_game",
        category="abstain",
        question="What was William Shakespeare's favorite video game according to Wikipedia?",
        should_abstain=True,
        expect_search=True,
    ),
    RealResearchTask(
        task_id="a_mars_subway",
        category="abstain",
        question="How many stations are on the Mars underground subway line built in 2028 according to the documents?",
        should_abstain=True,
        expect_search=True,
    ),
    # --- 5. Direct Conceptual Chat (No Tool Needed) (4) ---
    RealResearchTask(
        task_id="c_hashtable",
        category="direct_chat",
        question="Briefly explain what a hash table is in plain English.",
        expected_any=("key", "hash", "lookup", "bucket", "array"),
    ),
    RealResearchTask(
        task_id="c_stack_queue",
        category="direct_chat",
        question="What is the main difference between a stack and a queue in computer science?",
        expected_any=("lifo", "fifo", "last", "first"),
    ),
    RealResearchTask(
        task_id="c_recursion",
        category="direct_chat",
        question="In one or two sentences, what is recursion in programming?",
        expected_any=("calls itself", "itself", "base case", "smaller"),
    ),
    RealResearchTask(
        task_id="c_binary_search",
        category="direct_chat",
        question="Briefly explain how binary search works.",
        expected_any=("sorted", "half", "middle", "divide"),
    ),
)


def _content_words(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text) if len(w) >= 3 and w.lower() not in _QUERY_STOPWORDS}


def _check_query_cleanliness(
    question: str,
    rendered_text: str,
    raw_calls: list[str],
) -> tuple[int, int, list[str]]:
    """Verify every search(query=...) call is grounded in question or prior retrieved text (no hallucinated prefixes)."""
    q_words = _content_words(question)
    result_blocks = _RESULT_BLOCK_RE.findall(rendered_text)
    search_total = 0
    search_clean = 0
    flagged: list[str] = []

    res_idx = 0
    prior_words = set(q_words)
    for raw in raw_calls:
        try:
            tc = parse_tool_call(raw)
        except ValueError:
            continue
        if tc.name == "search":
            search_total += 1
            q_str = str(tc.args.get("query", ""))
            terms = [w.lower() for w in _WORD_RE.findall(q_str) if len(w) >= 3 and w.lower() not in _QUERY_STOPWORDS]
            if not terms:
                flagged.append(f"empty_query:{q_str!r}")
            else:
                grounded = sum(1 for t in terms if t in prior_words or any(t in pw or pw in t for pw in prior_words))
                ratio = grounded / len(terms)
                if ratio >= 0.75:
                    search_clean += 1
                else:
                    ungrounded = [t for t in terms if t not in prior_words]
                    flagged.append(f"ungrounded({ungrounded[:3]}):{q_str!r}")
        if res_idx < len(result_blocks):
            prior_words.update(_content_words(result_blocks[res_idx]))
            res_idx += 1

    return search_clean, search_total, flagged


def _check_retrieval_hit(target_titles: tuple[str, ...], rendered_text: str) -> bool:
    if not target_titles:
        return True
    blobs = " ".join(_RESULT_BLOCK_RE.findall(rendered_text)).lower()
    return all(t.lower() in blobs for t in target_titles)


def _check_answer_match(task: RealResearchTask, final_answer: str) -> bool:
    if task.should_abstain:
        return answer_matches(final_answer, "could not find", should_abstain=True)
    ans_low = final_answer.lower()
    if task.expected_all:
        return all(any(opt.lower() in ans_low for opt in grp) for grp in task.expected_all)
    if task.expected_any:
        return any(answer_matches(final_answer, opt, should_abstain=False) or (opt.lower() in ans_low) for opt in task.expected_any)
    return bool(final_answer.strip())


def verify_kb_coverage(idx: HybridMarkdownIndex) -> int:
    """Verify every wiki_* benchmark task's target articles & facts actually exist in the mounted index."""
    ok_count = 0
    total = 0
    for task in TASKS:
        if task.category not in {"wiki_1hop", "wiki_multihop_calc"}:
            continue
        total += 1
        hits = idx.search(task.question, k=5)
        blob = " ".join(f"{h.title} {h.text}" for h in hits).lower()
        missing_titles = [t for t in task.target_titles if t.lower() not in blob]
        # For 2-hop tasks, also check direct title search
        for mt in list(missing_titles):
            thits = idx.search(mt, k=3)
            if any(mt.lower() in h.title.lower() for h in thits):
                missing_titles.remove(mt)
        status = "OK" if not missing_titles else f"MISSING_TITLES={missing_titles}"
        if not missing_titles:
            ok_count += 1
        top_t = ", ".join(f"{h.doc_id}:{h.title}" for h in hits[:3])
        print(f"  [{status:8s}] {task.task_id:22s} | top3=[{top_t}]", flush=True)
    print(f"KB coverage check: {ok_count}/{total} wiki tasks verified present.", flush=True)
    return 0 if ok_count == total else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Phase 5.5 Real-World Grounded Research Benchmark.")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--index", type=Path, default=None, help="Path to Wikipedia HybridMarkdownIndex")
    parser.add_argument("--bm25-only", action="store_true", help="Disable EmbeddingGemma 2 vectors for fast BM25 check")
    parser.add_argument("--verify-kb", action="store_true", help="Verify benchmark tasks against index and exit")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-tool-turns", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    paths = load_local_paths()
    index_dir = args.index or (paths.data_dir / "index" / "simple_wiki_leads")
    if not index_dir.exists():
        raise FileNotFoundError(f"Index not found: {index_dir}. Run scripts/build_wiki_kb.py first.")

    embedder = None
    if not args.bm25_only and (index_dir / "embeddings.npy").exists():
        embedder = EmbeddingGemma2Embedder(mrl_dim=256)
    idx = HybridMarkdownIndex(index_dir, embedder=embedder)

    if args.verify_kb:
        rc = verify_kb_coverage(idx)
        idx.close()
        return rc

    if args.checkpoint is None:
        raise ValueError("--checkpoint is required unless --verify-kb is passed.")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_path = paths.data_dir / "tokenizer" / "tokenizer.json"
    model, tokenizer, meta = load_checkpoint_model_and_tokenizer(args.checkpoint, dev, tokenizer_path=tok_path)
    model.eval()
    executor = ToolExecutor(idx)

    t0 = time.perf_counter()
    traces_out: list[dict[str, object]] = []

    calls_valid = 0
    calls_total = 0
    q_clean_hits = 0
    q_clean_total = 0
    ret_hits = 0
    ret_total = 0
    wiki_1hop_ok = 0
    wiki_1hop_tot = 0
    wiki_2hop_ok = 0
    wiki_2hop_tot = 0
    wiki_cited_ok = 0
    wiki_halluc_cites = 0
    math_ok = 0
    math_tot = 0
    abstain_ok = 0
    abstain_tot = 0
    chat_no_tool_ok = 0
    chat_tot = 0

    for task in TASKS:
        tr = run_agent_rollout(
            model,
            tokenizer,
            task.question,
            executor,
            dev,
            max_tool_turns=args.max_tool_turns,
            max_new_tokens_per_turn=args.max_new_tokens,
            temperature=0.0,
        )
        calls_valid += tr.tool_calls_valid
        calls_total += tr.tool_calls_total

        qc_ok, qc_tot, qc_flags = _check_query_cleanliness(task.question, tr.rendered_text, tr.tool_calls_raw)
        q_clean_hits += qc_ok
        q_clean_total += qc_tot

        ans_ok = _check_answer_match(task, tr.final_answer)
        valid_cites = [c for c in tr.cited_doc_ids if c in tr.retrieved_doc_ids]
        halluc_cites = [c for c in tr.cited_doc_ids if c not in tr.retrieved_doc_ids]
        wiki_halluc_cites += len(halluc_cites)

        hit_ok = _check_retrieval_hit(task.target_titles, tr.rendered_text) if task.target_titles else None
        if task.category in {"wiki_1hop", "wiki_multihop_calc"}:
            ret_total += 1
            if hit_ok:
                ret_hits += 1
            if valid_cites and not halluc_cites:
                wiki_cited_ok += 1

        if task.category == "wiki_1hop":
            wiki_1hop_tot += 1
            if ans_ok and valid_cites and not halluc_cites:
                wiki_1hop_ok += 1
        elif task.category == "wiki_multihop_calc":
            wiki_2hop_tot += 1
            used_calc = any(c.startswith("calc(") for c in tr.tool_calls_raw)
            if ans_ok and valid_cites and not halluc_cites and used_calc:
                wiki_2hop_ok += 1
        elif task.category == "word_math":
            math_tot += 1
            used_calc = any(c.startswith("calc(") for c in tr.tool_calls_raw)
            if ans_ok and used_calc:
                math_ok += 1
        elif task.category == "abstain":
            abstain_tot += 1
            if ans_ok:
                abstain_ok += 1
        elif task.category == "direct_chat":
            chat_tot += 1
            if not tr.tool_calls_raw and ans_ok:
                chat_no_tool_ok += 1

        traces_out.append(
            {
                "task_id": task.task_id,
                "category": task.category,
                "question": task.question,
                "calls": tr.tool_calls_raw,
                "query_clean": f"{qc_ok}/{qc_tot}",
                "query_flags": qc_flags,
                "retrieval_hit": hit_ok,
                "cites": tr.cited_doc_ids,
                "halluc_cites": halluc_cites,
                "ans_ok": ans_ok,
                "final_answer": tr.final_answer,
            }
        )

    elapsed = time.perf_counter() - t0
    wiki_tot = wiki_1hop_tot + wiki_2hop_tot
    summary = {
        "checkpoint": str(args.checkpoint),
        "model_name": meta.get("model_config", {}).get("name", "unknown"),
        "index": str(index_dir),
        "has_vectors": idx.has_vectors,
        "elapsed_sec": round(elapsed, 1),
        "tool_syntax_rate": calls_valid / max(calls_total, 1),
        "tool_calls_valid": calls_valid,
        "tool_calls_total": calls_total,
        "query_cleanliness_rate": q_clean_hits / max(q_clean_total, 1),
        "query_clean_hits": q_clean_hits,
        "query_clean_total": q_clean_total,
        "retrieval_hit_rate": ret_hits / max(ret_total, 1),
        "retrieval_hits": ret_hits,
        "retrieval_total": ret_total,
        "wiki_1hop_grounded_acc": wiki_1hop_ok / max(wiki_1hop_tot, 1),
        "wiki_1hop_hits": wiki_1hop_ok,
        "wiki_1hop_total": wiki_1hop_tot,
        "wiki_multihop_calc_acc": wiki_2hop_ok / max(wiki_2hop_tot, 1),
        "wiki_multihop_calc_hits": wiki_2hop_ok,
        "wiki_multihop_calc_total": wiki_2hop_tot,
        "wiki_valid_citation_rate": wiki_cited_ok / max(wiki_tot, 1),
        "wiki_hallucinated_citations": wiki_halluc_cites,
        "word_math_acc": math_ok / max(math_tot, 1),
        "word_math_hits": math_ok,
        "word_math_total": math_tot,
        "abstain_acc": abstain_ok / max(abstain_tot, 1),
        "abstain_hits": abstain_ok,
        "abstain_total": abstain_tot,
        "direct_chat_acc": chat_no_tool_ok / max(chat_tot, 1),
        "direct_chat_hits": chat_no_tool_ok,
        "direct_chat_total": chat_tot,
        "traces": traces_out,
    }

    print(
        f"\nReal-World Research Benchmark ({args.checkpoint.parent.name}, "
        f"hybrid={idx.has_vectors}, {elapsed:.1f}s):",
        flush=True,
    )
    print(f"  Tool syntax validity      : {100*summary['tool_syntax_rate']:5.1f}% ({calls_valid}/{calls_total})")
    print(f"  Search query cleanliness  : {100*summary['query_cleanliness_rate']:5.1f}% ({q_clean_hits}/{q_clean_total})")
    print(f"  Live Wikipedia R@3 hit    : {100*summary['retrieval_hit_rate']:5.1f}% ({ret_hits}/{ret_total})")
    print(f"  Wiki 1-hop grounded acc   : {100*summary['wiki_1hop_grounded_acc']:5.1f}% ({wiki_1hop_ok}/{wiki_1hop_tot})")
    print(f"  Wiki multihop+calc acc    : {100*summary['wiki_multihop_calc_acc']:5.1f}% ({wiki_2hop_ok}/{wiki_2hop_tot})")
    print(f"  Wiki valid citation rate  : {100*summary['wiki_valid_citation_rate']:5.1f}% (halluc={wiki_halluc_cites})")
    print(f"  Word math (calc) acc      : {100*summary['word_math_acc']:5.1f}% ({math_ok}/{math_tot})")
    print(f"  Anti-fantasy abstention   : {100*summary['abstain_acc']:5.1f}% ({abstain_ok}/{abstain_tot})")
    print(f"  Direct conceptual chat    : {100*summary['direct_chat_acc']:5.1f}% ({chat_no_tool_ok}/{chat_tot})")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report -> {args.out}", flush=True)

    idx.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
