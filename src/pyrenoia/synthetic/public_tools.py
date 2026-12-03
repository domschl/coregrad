"""Normalizers converting cached public tool-calling and chat SFT corpora into coregrad Turns."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from pyrenoia.config import REPO_ROOT, load_local_paths, load_yaml
from pyrenoia.tools.calc import safe_calc
from pyrenoia.tools.protocol import DEFAULT_SYSTEM_PROMPT, Turn, format_tool_call

_HERMES_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_HERMES_RESP_RE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.DOTALL)
_GLAIVE_CALL_RE = re.compile(r"<functioncall>\s*(\{.*?\})\s*(?:<\|endoftext\|>|$)", re.DOTALL)
_GSM8K_CALC_RE = re.compile(r"<<([^<>]+)=([^<>]+)>>")
_QUERY_STOPWORDS = frozenset(
    {
        "what", "when", "where", "who", "why", "how", "which", "did", "does", "do",
        "is", "are", "was", "were", "the", "a", "an", "in", "of", "to", "for", "on",
        "at", "by", "with", "from", "as", "and", "or", "that", "this", "it", "be",
        "been", "being", "have", "has", "had", "can", "could", "would", "should",
        "will", "please", "tell", "me", "explain", "according", "documents", "document",
        "wikipedia", "article", "articles", "notes", "survey", "about", "there",
    }
)
_SMOLTALK_MATH_CONFLICT_RE = re.compile(
    r"\b(calculate|compute|evaluate|solve|simplify|derivative|integral|sum of|product of|"
    r"percentage|percent|how many|how much|what is \d|find the value|area of|volume of|"
    r"compound interest|total cost|average speed|convert \d)\b|\d+\s*[\+\-\*/\^=]\s*\d+",
    re.IGNORECASE,
)
_SMOLTALK_FACT_CONFLICT_RE = re.compile(
    r"^\s*(in what year|what year did|what year was|when was .+ born|when did .+ die|"
    r"who was the (first |current )?(president|prime minister|king|queen|inventor)|"
    r"what is the capital of|what is the population of|how tall is|how long is the)\b",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _is_simple_args(args: Any) -> bool:
    if not isinstance(args, dict) or len(args) > 4:
        return False
    return all(isinstance(v, (str, int, float, bool)) for v in args.values())


def _compact_tool_list(raw_tools: Any, max_tools: int = 4) -> str:
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except json.JSONDecodeError:
            return ""
    if not isinstance(raw_tools, list):
        return ""
    sigs: list[str] = []
    for item in raw_tools[:max_tools]:
        if not isinstance(item, dict):
            continue
        fn = item.get("function", item)
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name.isidentifier():
            continue
        params = fn.get("parameters", {})
        props = params.get("properties", params) if isinstance(params, dict) else {}
        arg_names = list(props.keys())[:4] if isinstance(props, dict) else []
        sigs.append(f"{name}({', '.join(arg_names)})")
    return ", ".join(sigs)


def iter_xlam_trajectories(files: list[Path], limit: int | None = None) -> Iterator[list[Turn]]:
    count = 0
    for f in files:
        rows = json.loads(f.read_text(encoding="utf-8"))
        for row in rows:
            query = str(row.get("query", "")).strip()
            if not query:
                continue
            try:
                answers = json.loads(row.get("answers", "[]"))
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(answers, list) or not (1 <= len(answers) <= 2):
                continue

            calls: list[str] = []
            valid = True
            for ans in answers:
                name = ans.get("name") if isinstance(ans, dict) else None
                args = ans.get("arguments") if isinstance(ans, dict) else None
                if not isinstance(name, str) or not name.isidentifier() or not _is_simple_args(args):
                    valid = False
                    break
                calls.append(format_tool_call(name, **args))
            if not valid:
                continue

            tool_sigs = _compact_tool_list(row.get("tools", "[]"))
            sys_prompt = (
                f"You have access to these tools: {tool_sigs}. Call the appropriate tool(s)."
                if tool_sigs
                else "Call the appropriate tool to answer the user."
            )
            turns = [Turn("system", sys_prompt), Turn("user", query)]
            for c in calls:
                turns.append(Turn("call", c))
            yield turns
            count += 1
            if limit is not None and count >= limit:
                return


def iter_hermes_trajectories(files: list[Path], limit: int | None = None) -> Iterator[list[Turn]]:
    count = 0
    for f in files:
        rows = json.loads(f.read_text(encoding="utf-8"))
        for row in rows:
            conv = row.get("conversations")
            if not isinstance(conv, list) or len(conv) < 2:
                continue
            turns: list[Turn] = []
            valid = True
            has_assistant = False

            for msg in conv:
                role = msg.get("from", "")
                val = str(msg.get("value", "")).strip()
                if not val:
                    continue
                if role == "system":
                    sigs = _compact_tool_list(row.get("tools", "[]"))
                    turns.append(
                        Turn("system", f"Available tools: {sigs}." if sigs else val[:400])
                    )
                elif role == "human":
                    turns.append(Turn("user", val))
                elif role == "tool":
                    m = _HERMES_RESP_RE.search(val)
                    turns.append(Turn("result", (m.group(1) if m else val)[:1200]))
                elif role == "gpt":
                    matches = list(_HERMES_CALL_RE.finditer(val))
                    if matches:
                        for m in matches:
                            try:
                                obj = json.loads(m.group(1))
                            except json.JSONDecodeError:
                                valid = False
                                break
                            name = obj.get("name")
                            args = obj.get("arguments", {})
                            if not isinstance(name, str) or not name.isidentifier() or not _is_simple_args(args):
                                valid = False
                                break
                            turns.append(Turn("call", format_tool_call(name, **args)))
                            has_assistant = True
                        if not valid:
                            break
                    else:
                        turns.append(Turn("assistant", val[:1500]))
                        has_assistant = True

            if valid and has_assistant and len(turns) >= 2:
                yield turns
                count += 1
                if limit is not None and count >= limit:
                    return


def iter_glaive_trajectories(files: list[Path], limit: int | None = None) -> Iterator[list[Turn]]:
    count = 0
    for f in files:
        rows = json.loads(f.read_text(encoding="utf-8"))
        for row in rows:
            chat = str(row.get("chat", "")).strip()
            if not chat:
                continue
            sys_raw = str(row.get("system", "")).strip()
            turns: list[Turn] = [Turn("system", sys_raw[:400] if sys_raw else "Use tools only when required.")]
            # Split simple USER: / ASSISTANT: / FUNCTION RESPONSE: blocks
            parts = re.split(r"\n*(USER:|ASSISTANT:|FUNCTION RESPONSE:)\s*", chat)
            valid = True
            has_assistant = False
            i = 1
            while i + 1 < len(parts):
                tag = parts[i]
                body = parts[i + 1].replace("<|endoftext|>", "").strip()
                i += 2
                if not body:
                    continue
                if tag == "USER:":
                    turns.append(Turn("user", body[:1000]))
                elif tag == "FUNCTION RESPONSE:":
                    turns.append(Turn("result", body[:1200]))
                elif tag == "ASSISTANT:":
                    m = _GLAIVE_CALL_RE.search(body)
                    if m:
                        try:
                            raw_json = m.group(1).replace("'", '"')
                            obj = json.loads(raw_json)
                        except json.JSONDecodeError:
                            valid = False
                            break
                        name = obj.get("name")
                        args = obj.get("arguments", {})
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except json.JSONDecodeError:
                                valid = False
                                break
                        if not isinstance(name, str) or not name.isidentifier() or not _is_simple_args(args):
                            valid = False
                            break
                        turns.append(Turn("call", format_tool_call(name, **args)))
                        has_assistant = True
                    else:
                        turns.append(Turn("assistant", body[:1500]))
                        has_assistant = True

            if valid and has_assistant and len(turns) >= 3:
                yield turns
                count += 1
                if limit is not None and count >= limit:
                    return


def iter_smoltalk_trajectories(
    files: list[Path],
    limit: int | None = None,
    use_default_system_prompt: bool = True,
    filter_tool_conflicts: bool = True,
) -> Iterator[list[Turn]]:
    count = 0
    for f in files:
        pf = pq.ParquetFile(f)
        if "messages" not in pf.schema_arrow.names:
            continue
        for batch in pf.iter_batches(batch_size=512, columns=["messages"]):
            for msgs in batch.column(0).to_pylist():
                if not isinstance(msgs, list) or len(msgs) < 2:
                    continue
                turns: list[Turn] = []
                total_chars = 0
                has_system = False
                for msg in msgs:
                    role = msg.get("role", "")
                    content = str(msg.get("content", "")).strip()
                    if not content or role not in ("system", "user", "assistant"):
                        continue
                    if role == "system":
                        has_system = True
                    turns.append(Turn(role, content))
                    total_chars += len(content)
                if len(turns) >= 2 and total_chars <= 5000 and any(t.role == "assistant" for t in turns):
                    if filter_tool_conflicts:
                        first_user = next((t.content for t in turns if t.role == "user"), "")
                        if _SMOLTALK_MATH_CONFLICT_RE.search(first_user) or _SMOLTALK_FACT_CONFLICT_RE.search(
                            first_user
                        ):
                            continue
                    # Align system prompt with cognitive-core default so the model learns
                    # to answer general chat / conceptual questions directly without calling tools.
                    if use_default_system_prompt and not has_system:
                        turns = [Turn("system", DEFAULT_SYSTEM_PROMPT), *turns]
                    yield turns
                    count += 1
                    if limit is not None and count >= limit:
                        return


def _build_search_query(question: str, *, max_words: int = 7) -> str:
    """Derive a clean keyword search query STRICTLY from the user's question (never leaking hidden titles)."""
    words = [w for w in re.findall(r"[A-Za-z0-9]+", question) if w.lower() not in _QUERY_STOPWORDS]
    dedup: list[str] = []
    seen: set[str] = set()
    for w in words:
        wl = w.lower()
        if wl not in seen:
            seen.add(wl)
            dedup.append(w)
        if len(dedup) >= max_words:
            break
    return " ".join(dedup) if dedup else question.strip()[:80]


def _random_doc_id(rng: random.Random) -> str:
    """Sample realistic diverse document IDs so models never overfit to a single prefix like d0xxx."""
    style = rng.randrange(6)
    if style == 0:
        return f"w{rng.randint(1, 99999):06d}"
    if style == 1:
        return f"d{rng.randint(100, 9999)}"
    if style == 2:
        return f"doc_{rng.randint(10, 999)}{rng.choice('abcdefgh')}"
    if style == 3:
        return f"art_{rng.randint(1, 9999)}"
    if style == 4:
        return f"p{rng.randint(10, 9999)}"
    return f"ref_{rng.randint(1, 999)}"


def _is_self_contained_question(title: str, question: str) -> bool:
    """Return True if the question itself names the subject (avoids SQuAD 'when was it founded?' traps)."""
    q_low = question.lower()
    title_words = [
        w.lower()
        for w in re.findall(r"[A-Za-z0-9]+", title.replace("_", " "))
        if len(w) >= 4 and w.lower() not in _QUERY_STOPWORDS
    ]
    if not title_words:
        return False
    return any(tw in q_low for tw in title_words)


def _extract_supporting_sentence(context: str, answer: str) -> str | None:
    """Locate the single clean sentence in `context` that contains `answer`."""
    ans_low = answer.strip().lower()
    if not ans_low:
        return None
    for sent in _SENT_SPLIT_RE.split(context.strip()):
        s = sent.strip()
        if ans_low in s.lower() and 20 <= len(s) <= 280:
            return s
    return None


def iter_squad_v2_trajectories(
    files: list[Path],
    limit: int | None = None,
    seed: int = 2026,
    *,
    require_self_contained: bool = True,
) -> Iterator[list[Turn]]:
    """Convert self-contained SQuAD v2 passages into clean, title-leak-free grounded search+cite trajectories."""
    rng = random.Random(seed)
    rows_pool: list[dict[str, Any]] = []
    for f in files:
        pf = pq.ParquetFile(f)
        tbl = pf.read(columns=["title", "context", "question", "answers"])
        rows_pool.extend(tbl.to_pylist())

    if not rows_pool:
        return

    by_title: dict[str, list[str]] = {}
    for row in rows_pool:
        title = str(row.get("title", "")).replace("_", " ").strip()
        ctx = str(row.get("context", "")).strip()
        if title and ctx:
            lst = by_title.setdefault(title, [])
            if len(lst) < 5 and ctx not in lst:
                lst.append(ctx)
    all_titles = list(by_title.keys())
    rng.shuffle(rows_pool)

    count = 0
    for row in rows_pool:
        title = str(row.get("title", "")).replace("_", " ").strip()
        context = str(row.get("context", "")).strip()
        question = str(row.get("question", "")).strip()
        answers_obj = row.get("answers") or {}
        ans_texts = answers_obj.get("text", []) if isinstance(answers_obj, dict) else []
        if not title or not context or not question or len(context) > 1600:
            continue
        if require_self_contained and not _is_self_contained_question(title, question):
            continue

        used_ids: set[str] = set()

        def _next_id(seen: set[str] = used_ids) -> str:
            for _ in range(20):
                cand = _random_doc_id(rng)
                if cand not in seen:
                    seen.add(cand)
                    return cand
            cand = f"doc_{len(seen) + 100}"
            seen.add(cand)
            return cand

        target_id = _next_id()
        hits: list[dict[str, object]] = [
            {"doc_id": target_id, "title": title, "span": [0, len(context)], "text": context}
        ]
        n_dist = rng.choice([1, 2])
        for _ in range(n_dist):
            other_t = rng.choice(all_titles)
            if other_t == title:
                continue
            other_ctx = rng.choice(by_title[other_t])[:900]
            hits.append(
                {"doc_id": _next_id(), "title": other_t, "span": [0, len(other_ctx)], "text": other_ctx}
            )
        rng.shuffle(hits)

        query = _build_search_query(question)
        res_json = json.dumps(hits, ensure_ascii=False)

        if ans_texts:
            ans = str(ans_texts[0]).strip()
            if not ans:
                continue
            support_sent = _extract_supporting_sentence(context, ans)
            cite = f"<|cite|>{target_id}<|/cite|>"
            if support_sent is not None:
                clean_sent = support_sent.rstrip(". ")
                tpl = rng.randrange(3)
                if tpl == 0:
                    final_ans = f"According to the documents, {clean_sent} {cite}."
                elif tpl == 1:
                    final_ans = f"{ans}. Specifically, {clean_sent} {cite}."
                else:
                    final_ans = f"{clean_sent} {cite}."
                think_post = f"Document {target_id} ({title}) states: {clean_sent}."
            else:
                final_ans = f"According to the documents, the answer is {ans} {cite}."
                think_post = f"Document {target_id} ({title}) directly answers the question: {ans}."

            turns = [
                Turn("system", DEFAULT_SYSTEM_PROMPT),
                Turn("user", question),
                Turn("think", f"Search the documents for {query}."),
                Turn("call", format_tool_call("search", query=query, k=3)),
                Turn("result", res_json),
                Turn("think", think_post),
                Turn("assistant", final_ans),
            ]
        else:
            hit_titles = ", ".join(str(h["title"]) for h in hits[:3])
            turns = [
                Turn("system", DEFAULT_SYSTEM_PROMPT),
                Turn("user", question),
                Turn("think", f"Search the documents for {query}."),
                Turn("call", format_tool_call("search", query=query, k=3)),
                Turn("result", res_json),
                Turn(
                    "think",
                    f"I checked the retrieved passages ({hit_titles}), and none of them contain the answer. I should abstain.",
                ),
                Turn("assistant", "I could not find the answer to that question in the available documents."),
            ]

        yield turns
        count += 1
        if limit is not None and count >= limit:
            return


def iter_hotpotqa_trajectories(
    files: list[Path],
    limit: int | None = None,
    seed: int = 2026,
    *,
    abstain_ratio: float = 0.12,
) -> Iterator[list[Turn]]:
    """Convert HotpotQA multi-hop Wikipedia lead paragraphs into clean, grounded 1-2 hop RAG trajectories.

    All queries are derived strictly from the user question (hop 1) or from text actually returned in hop 1
    results (hop 2) — never leaking hidden gold titles. Every trajectory is verified against live BM25
    retrieval over the 10-paragraph pool so the assistant always synthesizes strictly from retrieved text.
    """
    from pyrenoia.tools.retriever import Document, InMemoryBM25Retriever

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for f in files:
        pf = pq.ParquetFile(f)
        tbl = pf.read(columns=["question", "answer", "type", "supporting_facts", "context"])
        rows.extend(tbl.to_pylist())
    if not rows:
        return
    rng.shuffle(rows)

    count = 0
    for row in rows:
        question = str(row.get("question", "")).strip()
        answer = str(row.get("answer", "")).strip()
        sf = row.get("supporting_facts") or {}
        ctx = row.get("context") or {}
        ctx_titles = ctx.get("title") or []
        ctx_sents = ctx.get("sentences") or []
        sf_titles = sf.get("title") or []
        sf_sids = sf.get("sent_id") or []
        if not question or not answer or not ctx_titles or not sf_titles:
            continue

        # Map each title to its full lead paragraph and its sentence list
        title_to_sents: dict[str, list[str]] = {}
        for t, s_list in zip(ctx_titles, ctx_sents, strict=False):
            t_str = str(t).strip()
            sents = [str(s).strip() for s in s_list if str(s).strip()]
            if t_str and sents:
                title_to_sents[t_str] = sents

        gold_titles: list[str] = []
        gold_sents_by_title: dict[str, list[str]] = {}
        for t, sid in zip(sf_titles, sf_sids, strict=False):
            t_str = str(t).strip()
            if t_str not in title_to_sents:
                continue
            if t_str not in gold_titles:
                gold_titles.append(t_str)
            sents = title_to_sents[t_str]
            if isinstance(sid, int) and 0 <= sid < len(sents):
                s_val = sents[sid]
                lst = gold_sents_by_title.setdefault(t_str, [])
                if s_val not in lst:
                    lst.append(s_val)

        if len(gold_titles) < 1:
            continue

        # Build diverse doc_ids for the 10-article local pool
        used_ids: set[str] = set()
        docs: list[Document] = []
        title_to_id: dict[str, str] = {}
        for t_str, sents in title_to_sents.items():
            text = " ".join(sents)
            if len(text) > 1200:
                text = text[:1200].rsplit(" ", 1)[0]
            did = _random_doc_id(rng)
            while did in used_ids:
                did = _random_doc_id(rng)
            used_ids.add(did)
            title_to_id[t_str] = did
            docs.append(Document(doc_id=did, title=t_str, text=text, source="wikipedia"))

        # Optional negative/abstention variant: remove gold docs so search returns distractors only
        make_abstain = rng.random() < abstain_ratio
        if make_abstain:
            neg_docs = [d for d in docs if d.title not in gold_titles]
            if len(neg_docs) < 3:
                continue
            ret = InMemoryBM25Retriever(neg_docs)
            q1 = _build_search_query(question)
            hits1 = ret.search(q1, k=3)
            if not hits1:
                continue
            res1 = json.dumps(
                [{"doc_id": h.doc_id, "title": h.title, "span": [h.start, h.end], "text": h.text} for h in hits1],
                ensure_ascii=False,
            )
            hit_titles = ", ".join(h.title for h in hits1)
            yield [
                Turn("system", DEFAULT_SYSTEM_PROMPT),
                Turn("user", question),
                Turn("think", f"Search the documents for {q1}."),
                Turn("call", format_tool_call("search", query=q1, k=3)),
                Turn("result", res1),
                Turn(
                    "think",
                    f"The retrieved documents ({hit_titles}) do not contain the facts needed to answer this question. I should abstain.",
                ),
                Turn("assistant", "I could not find enough information in the available documents to answer that question."),
            ]
            count += 1
            if limit is not None and count >= limit:
                return
            continue

        ret = InMemoryBM25Retriever(docs)
        q1 = _build_search_query(question)
        hits1 = ret.search(q1, k=3)
        if not hits1:
            continue
        retrieved_titles = {h.title for h in hits1}
        res1 = json.dumps(
            [{"doc_id": h.doc_id, "title": h.title, "span": [h.start, h.end], "text": h.text} for h in hits1],
            ensure_ascii=False,
        )

        turns: list[Turn] = [
            Turn("system", DEFAULT_SYSTEM_PROMPT),
            Turn("user", question),
            Turn("think", f"Search the documents for {q1}."),
            Turn("call", format_tool_call("search", query=q1, k=3)),
            Turn("result", res1),
        ]

        # If a second gold supporting article wasn't found on hop 1, execute a grounded hop-2 search
        missing_gold = [gt for gt in gold_titles if gt not in retrieved_titles]
        if missing_gold:
            # Ground hop-2 query strictly in bridge entity that ALREADY appeared in hop-1 retrieved text or question
            hop1_text_low = (question + " " + " ".join(h.text for h in hits1)).lower()
            bridge_target = None
            for mg in missing_gold:
                if mg.lower() in hop1_text_low:
                    bridge_target = mg
                    break
            if bridge_target is None:
                continue
            q2 = _build_search_query(bridge_target, max_words=6)
            if q2.lower() == q1.lower():
                continue
            hits2 = ret.search(q2, k=3)
            if not hits2:
                continue
            retrieved_titles.update(h.title for h in hits2)
            res2 = json.dumps(
                [{"doc_id": h.doc_id, "title": h.title, "span": [h.start, h.end], "text": h.text} for h in hits2],
                ensure_ascii=False,
            )
            turns.extend(
                [
                    Turn("think", f"Now search for {bridge_target} to find the remaining facts."),
                    Turn("call", format_tool_call("search", query=q2, k=3)),
                    Turn("result", res2),
                ]
            )

        if not all(gt in retrieved_titles for gt in gold_titles):
            continue

        # Synthesize a faithful, multi-sentence cited answer directly from retrieved supporting sentences
        evidence_clauses: list[str] = []
        for gt in gold_titles[:2]:
            did = title_to_id[gt]
            s_list = gold_sents_by_title.get(gt) or title_to_sents[gt][:1]
            sent = s_list[0].strip().rstrip(". ")
            if len(sent) > 220:
                sent = sent[:220].rsplit(" ", 1)[0].rstrip(".,; ")
            evidence_clauses.append(f"{sent} <|cite|>{did}<|/cite|>.")

        # Synthesize a concise, faithful, multi-sentence cited answer directly from retrieved supporting sentences
        evidence_clauses: list[str] = []
        cite_ids: list[str] = []
        for gt in gold_titles[:2]:
            did = title_to_id[gt]
            cite_ids.append(did)
            s_list = gold_sents_by_title.get(gt) or title_to_sents[gt][:1]
            sent = s_list[0].strip().rstrip(". ")
            if len(sent) > 160:
                sent = sent[:160].rsplit(" ", 1)[0].rstrip(".,; ")
            evidence_clauses.append(f"{sent} <|cite|>{did}<|/cite|>.")

        ans_low = answer.lower()
        joined_clauses = " ".join(evidence_clauses)
        if ans_low in {"yes", "no"}:
            final_ans = f"{answer.capitalize()}. {joined_clauses}"
        elif any(ans_low in cl.lower() for cl in evidence_clauses):
            style = rng.randrange(4)
            if style == 0:
                final_ans = f"{joined_clauses}"
            elif style == 1:
                final_ans = f"According to the documents, {answer}. {joined_clauses}"
            elif style == 2:
                final_ans = f"The retrieved records show {answer}: {joined_clauses}"
            else:
                final_ans = f"{answer.capitalize() if ans_low == answer else answer} — {joined_clauses}"
        else:
            style = rng.randrange(3)
            if style == 0:
                final_ans = f"{joined_clauses} So the answer is {answer}."
            elif style == 1:
                final_ans = f"Based on the documents, the answer is {answer}. {joined_clauses}"
            else:
                final_ans = f"{joined_clauses} Therefore, {answer}."

        think_short = f"Docs {', '.join(cite_ids)} establish that the answer is {answer}."
        turns.extend(
            [
                Turn("think", think_short),
                Turn("assistant", final_ans),
            ]
        )
        yield turns
        count += 1
        if limit is not None and count >= limit:
            return


def _match_drop_two_number_expr(passage: str, target_num: float) -> str | None:
    """Find a verified two-number arithmetic expression from numbers present in `passage` equaling `target_num`."""
    raw_nums = re.findall(r"\b\d+(?:\.\d+)?\b", passage)
    vals: list[tuple[str, float]] = []
    seen_s: set[str] = set()
    for s in raw_nums:
        if s in seen_s or len(s) > 8:
            continue
        try:
            v = float(s)
        except ValueError:
            continue
        if v == 0.0:
            continue
        seen_s.add(s)
        vals.append((s, v))
        if len(vals) >= 18:
            break

    tol = 1e-4
    # First check direct percentage-complement pattern (common in DROP: "X% ... how many percent did not?")
    for sa, va in vals:
        if 1.0 <= va <= 99.0 and "%" in passage and abs((100.0 - va) - target_num) < tol:
            return f"100 - {sa}" if abs(target_num - round(target_num)) < tol else f"round(100 - {sa}, 2)"

    for i in range(len(vals)):
        sa, va = vals[i]
        for j in range(i + 1, len(vals)):
            sb, vb = vals[j]
            if va == vb:
                continue
            for expr, res in (
                (f"{sa} - {sb}", va - vb),
                (f"{sb} - {sa}", vb - va),
                (f"{sa} + {sb}", va + vb),
            ):
                if abs(res - target_num) < tol:
                    return expr
    return None


def iter_drop_trajectories(
    files: list[Path],
    limit: int | None = None,
    seed: int = 2026,
    *,
    require_calc_ratio: float = 0.0,
) -> Iterator[list[Turn]]:
    """Convert ucinlp/drop real Wikipedia reading + discrete arithmetic/span QA into grounded search(+calc)+cite traces."""
    from pyrenoia.tools.dsl import safe_dsl

    rng = random.Random(seed)
    rows_pool: list[dict[str, Any]] = []
    for f in files:
        pf = pq.ParquetFile(f)
        tbl = pf.read(columns=["section_id", "passage", "question", "answers_spans"])
        rows_pool.extend(tbl.to_pylist())
    if not rows_pool:
        return

    by_sec: dict[str, str] = {}
    for row in rows_pool:
        sec = str(row.get("section_id", "")).strip()
        pas = str(row.get("passage", "")).strip()
        if sec and 140 <= len(pas) <= 1200 and sec not in by_sec:
            by_sec[sec] = pas
    all_secs = list(by_sec.keys())
    rng.shuffle(rows_pool)

    _pronoun_start = re.compile(r"\b(it|its|they|their|them|this team|the game|that year|the player)\b", re.IGNORECASE)
    count = 0
    for row in rows_pool:
        sec = str(row.get("section_id", "")).strip()
        passage = str(row.get("passage", "")).strip()
        question = str(row.get("question", "")).strip()
        spans_obj = row.get("answers_spans") or {}
        spans = spans_obj.get("spans", []) if isinstance(spans_obj, dict) else []
        types = spans_obj.get("types", []) if isinstance(spans_obj, dict) else []
        if not sec or not (120 <= len(passage) <= 1500) or not question or not spans:
            continue
        ans = str(spans[0]).strip()
        ans_type = str(types[0]).strip() if types else "span"
        if not ans or len(ans) > 80:
            continue
        # Ensure search query has concrete content anchors (avoid tiny pronoun-only DROP fragments)
        q_terms = _build_search_query(question, max_words=7)
        if len(q_terms.split()) < 3:
            continue
        if _pronoun_start.match(question) and not any(w[0].isupper() for w in q_terms.split()[1:]):
            continue

        # Check whether numeric DROP answers match a verifiable 2-number calc() from passage numbers
        calc_expr: str | None = None
        calc_val: str | None = None
        if ans_type == "number":
            try:
                t_num = float(ans.replace(",", ""))
                cand_expr = _match_drop_two_number_expr(passage, t_num)
                if cand_expr is not None:
                    calc_val = safe_dsl(cand_expr)
                    if abs(float(calc_val) - t_num) < 1e-4:
                        calc_expr = cand_expr
            except (ValueError, ArithmeticError, OverflowError):
                calc_expr = None
        if rng.random() < require_calc_ratio and calc_expr is None:
            continue

        used_ids: set[str] = set()
        target_id = _random_doc_id(rng)
        used_ids.add(target_id)
        # Human-readable title from section_id (never leaked into query)
        title = sec.replace("_", " ").title()
        hits: list[dict[str, object]] = [
            {"doc_id": target_id, "title": title, "span": [0, len(passage)], "text": passage}
        ]
        n_dist = rng.choice([1, 2])
        for _ in range(n_dist):
            o_sec = rng.choice(all_secs)
            if o_sec == sec:
                continue
            did = _random_doc_id(rng)
            while did in used_ids:
                did = _random_doc_id(rng)
            used_ids.add(did)
            o_pas = by_sec[o_sec][:800]
            hits.append(
                {"doc_id": did, "title": o_sec.replace("_", " ").title(), "span": [0, len(o_pas)], "text": o_pas}
            )
        rng.shuffle(hits)

        turns: list[Turn] = [
            Turn("system", DEFAULT_SYSTEM_PROMPT),
            Turn("user", question),
            Turn("think", f"Search the documents for {q_terms}."),
            Turn("call", format_tool_call("search", query=q_terms, k=3)),
            Turn("result", json.dumps(hits, ensure_ascii=False)),
        ]
        cite = f"<|cite|>{target_id}<|/cite|>"
        if calc_expr is not None and calc_val is not None:
            turns.extend(
                [
                    Turn("think", f"Document {target_id} provides the figures. Compute {calc_expr}."),
                    Turn("call", format_tool_call("calc", expr=calc_expr)),
                    Turn("result", calc_val),
                    Turn("think", f"The calculation gives {calc_val}."),
                    Turn(
                        "assistant",
                        rng.choice(
                            (
                                f"Based on the passage {cite}, calculating {calc_expr} gives {calc_val}.",
                                f"From the figures in {cite}, the answer is {calc_val}.",
                                f"According to the document {cite}, the result is {calc_val}.",
                            )
                        ),
                    ),
                ]
            )
        else:
            support = _extract_supporting_sentence(passage, ans)
            if support and len(support) <= 180:
                clean_s = support.rstrip(". ")
                final_ans = rng.choice(
                    (
                        f"{clean_s} {cite}.",
                        f"According to the document {cite}, {ans} ({clean_s}).",
                        f"The passage states that {ans}: {clean_s} {cite}.",
                    )
                )
            else:
                final_ans = rng.choice(
                    (
                        f"According to the retrieved passage, the answer is {ans} {cite}.",
                        f"The document gives {ans} {cite}.",
                        f"Based on {cite}, the answer is {ans}.",
                    )
                )
            turns.extend(
                [
                    Turn("think", f"Document {target_id} answers the question: {ans}."),
                    Turn("assistant", final_ans),
                ]
            )

        yield turns
        count += 1
        if limit is not None and count >= limit:
            return


def iter_svamp_trajectories(
    files: list[Path],
    limit: int | None = None,
    seed: int = 2026,
) -> Iterator[list[Turn]]:
    """Convert ChilleD/SVAMP word math problems into verified varied calc() trajectories."""
    from pyrenoia.tools.dsl import safe_dsl

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for f in files:
        pf = pq.ParquetFile(f)
        tbl = pf.read(columns=["Body", "Question", "Equation", "Answer"])
        rows.extend(tbl.to_pylist())
    if not rows:
        return
    rng.shuffle(rows)

    count = 0
    for row in rows:
        body = str(row.get("Body", "")).strip()
        q_part = str(row.get("Question", "")).strip()
        eq_raw = str(row.get("Equation", "")).strip()
        ans_raw = str(row.get("Answer", "")).strip()
        if not body or not q_part or not eq_raw or not ans_raw:
            continue

        # Clean extra outer parens & trailing .0 on integer literals for tidy calc() calls
        expr = re.sub(r"\b(\d+)\.0\b", r"\1", eq_raw)
        expr = re.sub(r"\s+", " ", expr).strip()
        if expr.startswith("( ") and expr.endswith(" )"):
            inner = expr[2:-2].strip()
            # Keep balanced parens check simple
            bal = 0
            ok_strip = True
            for ch in inner:
                bal += (ch == "(") - (ch == ")")
                if bal < 0:
                    ok_strip = False
                    break
            if ok_strip and bal == 0:
                expr = inner

        try:
            computed = safe_dsl(expr)
            c_val = float(computed)
            a_val = float(ans_raw.replace(",", ""))
        except (ValueError, ArithmeticError, OverflowError):
            continue
        if abs(c_val - a_val) > 1e-4:
            continue

        sep = rng.choice([" ", "\n", " — "])
        prompt = f"{body}{sep}{q_part}"
        if rng.random() < 0.25:
            prompt = rng.choice(
                (
                    f"Can you work this out? {body} {q_part}",
                    f"Please solve: {body} {q_part}",
                    f"Quick math question: {body} {q_part}",
                )
            )
        final_ans = rng.choice(
            (
                f"The answer is {computed}.",
                f"That works out to {computed}.",
                f"The final result is {computed}.",
                f"Calculated using {expr}, the result is {computed}.",
            )
        )
        yield [
            Turn("system", DEFAULT_SYSTEM_PROMPT),
            Turn("user", prompt),
            Turn("think", f"Translate the problem into arithmetic and evaluate {expr}."),
            Turn("call", format_tool_call("calc", expr=expr)),
            Turn("result", computed),
            Turn("think", f"The result is {computed}."),
            Turn("assistant", final_ans),
        ]
        count += 1
        if limit is not None and count >= limit:
            return


_ABSTAIN_TRAPS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("In what year was {title} painted bright purple according to the documents?", ("purple", "painted"), "whether {title} was ever painted purple"),
    ("Which Nobel Prize did {title} win according to Wikipedia?", ("nobel",), "any Nobel Prize won by {title}"),
    ("What did {title} say about the iPhone 15 according to the documents?", ("iphone", "smartphone"), "anything about the iPhone 15 in {title}"),
    ("What is the exact boiling point of {title} in Kelvin according to the documents?", ("kelvin", "boiling"), "any boiling point in Kelvin for {title}"),
    ("How many underground subway stations are inside {title} according to the documents?", ("subway", "underground station"), "underground subway stations in {title}"),
    ("What was {title}'s favorite video game according to Wikipedia?", ("video game", "nintendo", "playstation"), "any favorite video game for {title}"),
    ("In what year did the 2029 world championship take place at {title} according to the documents?", ("2029", "2028"), "a 2029 championship at {title}"),
    ("How many moon colonies were founded by {title} in 2030?", ("moon colon", "2030"), "moon colonies in 2030 for {title}"),
    ("What was the secret recipe discovered inside {title} in 2027?", ("secret recipe", "2027"), "a secret recipe from 2027 in {title}"),
)


def iter_entity_matched_abstain_trajectories(
    squad_files: list[Path],
    hotpot_files: list[Path],
    limit: int = 8000,
    seed: int = 2026,
) -> Iterator[list[Turn]]:
    """Generate hard anti-fantasy traps where the REAL entity article is returned, yet lacks the asked attribute."""
    rng = random.Random(seed)
    articles: list[tuple[str, str]] = []
    seen_titles: set[str] = set()

    for f in squad_files:
        pf = pq.ParquetFile(f)
        tbl = pf.read(columns=["title", "context"])
        for row in tbl.to_pylist():
            t = str(row.get("title", "")).replace("_", " ").strip()
            c = str(row.get("context", "")).strip()
            if t and 140 <= len(c) <= 1200 and t not in seen_titles and not re.search(r"^(list|index) ", t.lower()):
                seen_titles.add(t)
                articles.append((t, c))
            if len(articles) >= max(limit * 2, 12000):
                break
        if len(articles) >= max(limit * 2, 12000):
            break

    for f in hotpot_files:
        if len(articles) >= max(limit * 3, 20000):
            break
        pf = pq.ParquetFile(f)
        tbl = pf.read(columns=["context"])
        for row in tbl.to_pylist():
            ctx = row.get("context") or {}
            for t, s_list in zip(ctx.get("title") or [], ctx.get("sentences") or [], strict=False):
                t_str = str(t).strip()
                text = " ".join(str(s).strip() for s in s_list if str(s).strip())
                if t_str and 140 <= len(text) <= 1200 and t_str not in seen_titles:
                    seen_titles.add(t_str)
                    articles.append((t_str, text))
            if len(articles) >= max(limit * 3, 20000):
                break

    if len(articles) < 4:
        return
    rng.shuffle(articles)

    count = 0
    for i in range(len(articles)):
        title, text = articles[i]
        # Skip overly punctuation-heavy disambig/parenthetical titles
        if "(" in title or len(title) > 55:
            continue
        q_tpl, forbidden_kws, topic_tpl = rng.choice(_ABSTAIN_TRAPS)
        question = q_tpl.format(title=title)
        q_terms = _build_search_query(question, max_words=7)

        used_ids: set[str] = set()
        target_id = _random_doc_id(rng)
        used_ids.add(target_id)
        hits: list[dict[str, object]] = [
            {"doc_id": target_id, "title": title, "span": [0, len(text)], "text": text}
        ]
        # Pick 2 distractors from elsewhere in the shuffled pool
        for off in (1, 2):
            dt, dtxt = articles[(i + off * 7) % len(articles)]
            if dt == title:
                continue
            did = _random_doc_id(rng)
            while did in used_ids:
                did = _random_doc_id(rng)
            used_ids.add(did)
            hits.append({"doc_id": did, "title": dt, "span": [0, len(dtxt[:750])], "text": dtxt[:750]})

        joined_low = " ".join(f"{h['title']} {h['text']}" for h in hits).lower()
        if any(kw in joined_low for kw in forbidden_kws):
            continue
        rng.shuffle(hits)

        missing_topic = topic_tpl.format(title=title)
        final_ans = rng.choice(
            (
                f"I could not find any mention of {missing_topic} in the available documents.",
                f"The retrieved documents about {title} do not contain that information, so I cannot answer.",
                "I could not find the answer to that question in the retrieved articles.",
                f"None of the retrieved passages mention {missing_topic}.",
            )
        )
        yield [
            Turn("system", DEFAULT_SYSTEM_PROMPT),
            Turn("user", question),
            Turn("think", f"Search the documents for {q_terms}."),
            Turn("call", format_tool_call("search", query=q_terms, k=3)),
            Turn("result", json.dumps(hits, ensure_ascii=False)),
            Turn(
                "think",
                f"I checked {target_id} ({title}), and it does not mention {missing_topic}. I must abstain instead of guessing.",
            ),
            Turn("assistant", final_ans),
        ]
        count += 1
        if count >= limit:
            return


def convert_gsm8k_row(question: str, answer_text: str) -> list[Turn] | None:
    """Convert one GSM8K solution with <<expr=val>> tags into a verified calc() trajectory.

    Never leaks the computed numeric result into <|think|> before calling calc(expr=...) so the model
    learns to wait for and read <|result|> across multi-step calculations.
    """
    if "####" not in answer_text:
        return None
    body, final_part = answer_text.rsplit("####", 1)
    final_num = final_part.strip().replace(",", "")
    if not final_num:
        return None

    calc_matches = list(_GSM8K_CALC_RE.finditer(body))
    if not calc_matches or len(calc_matches) > 5:
        return None

    turns: list[Turn] = [
        Turn("system", DEFAULT_SYSTEM_PROMPT),
        Turn("user", question.strip()),
    ]
    lines = [ln.strip() for ln in body.strip().splitlines() if ln.strip()]
    any_valid_call = False
    for line in lines:
        matches = list(_GSM8K_CALC_RE.finditer(line))
        if not matches:
            continue
        for idx_m, m in enumerate(matches):
            raw_expr = m.group(1).strip().replace(",", "").replace("x", "*").replace("X", "*")
            try:
                computed = safe_calc(raw_expr)
            except (ValueError, ArithmeticError, OverflowError):
                return None
            # Keep only the problem-setup prefix before the first '=' or '<<' (never the answer!)
            if idx_m == 0:
                prefix = line[: m.start()].split("=", 1)[0].strip(" :-,.")
                if prefix and len(prefix) <= 100 and not prefix.replace(".", "").isdigit():
                    think_text = f"{prefix}: compute {raw_expr}."
                else:
                    think_text = f"Compute {raw_expr}."
            else:
                think_text = f"Next, compute {raw_expr}."
            turns.append(Turn("think", think_text))
            turns.append(Turn("call", format_tool_call("calc", expr=raw_expr)))
            turns.append(Turn("result", computed))
            any_valid_call = True

    if not any_valid_call:
        return None

    turns.append(Turn("think", f"The calculations give {final_num}."))
    turns.append(Turn("assistant", f"The final answer is {final_num}."))
    return turns


def iter_gsm8k_trajectories(files: list[Path], limit: int | None = None) -> Iterator[list[Turn]]:
    count = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=512, columns=["question", "answer"]):
            qs = batch.column(0).to_pylist()
            ans_list = batch.column(1).to_pylist()
            for q, a in zip(qs, ans_list, strict=True):
                if not isinstance(q, str) or not isinstance(a, str):
                    continue
                turns = convert_gsm8k_row(q, a)
                if turns is not None:
                    yield turns
                    count += 1
                    if limit is not None and count >= limit:
                        return


def generate_doc_calc_trajectories(n: int, seed: int) -> list[tuple[str, list[Turn]]]:
    """Generate realistic read-document-formula/numbers -> calc() -> cited-sentence trajectories."""
    from pyrenoia.tools.dsl import safe_dsl as safe_dsl_calc

    rng = random.Random(seed)
    records: list[tuple[str, list[Turn]]] = []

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
                val = safe_dsl_calc(expr)
                pct = safe_dsl_calc(f"round((1 - {tc} / {th}) * 100, 2)")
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
                val = safe_dsl_calc(expr)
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
                val = safe_dsl_calc(expr)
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
                val = safe_dsl_calc(expr)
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
            person = f"{rng.choice(entities_a)} {rng.choice(entities_b)}"
            birth = rng.randint(1550, 1940)
            age = rng.randint(35, 92)
            death = birth + age
            note = f"{person} ({birth}–{death}) was a natural philosopher and author known for early observatory catalogs."
            q = f"Using the birth and death years of {person} in the documents, how old were they when they died?"
            sq = _build_search_query(q)
            expr = f"{death} - {birth}"
            val = safe_dsl_calc(expr)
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
            val = safe_dsl_calc(expr)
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
            n_items = rng.randint(2, 7)
            unit_p = rng.choice([2.5, 3.25, 3.5, 4.0, 4.5, 5.25, 6.5])
            shared = rng.choice([8, 10, 12, 14, 16, 18, 20, 24])
            people = rng.choice([2, 3, 4])
            item_name = rng.choice(["coffees", "tickets", "notebooks", "sandwiches", "books"])
            shared_name = rng.choice(["cake", "pizza", "taxi fare", "delivery fee", "dessert"])
            expr1 = f"{n_items} * {unit_p}"
            v1 = safe_dsl_calc(expr1)
            expr2 = f"round({v1} + {shared} / {people}, 2)"
            v2 = safe_dsl_calc(expr2)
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
                    f"The {n_items} {item_name} cost {v1} euros and your share of the {shared_name} is {safe_dsl_calc(f'round({shared}/{people}, 2)')} euros, for a total of {v2} euros.",
                ),
            ]
        else:
            sub = rng.randrange(3)
            if sub == 0:
                a = rng.randint(1, 250)
                b = rng.randint(1, 250)
                op = rng.choice(["+", "-", "*"])
                expr = f"{a} {op} {b}"
                val = safe_dsl_calc(expr)
                q = rng.choice([f"Please calculate {a}{op}{b}", f"What is {a} {op} {b}?", f"Compute {a} {op} {b}."])
                ans = f"{a} {op} {b} = {val}."
            elif sub == 1:
                pct = rng.choice([5, 10, 12, 15, 18, 20, 25, 30])
                base = rng.randint(20, 1200)
                expr = f"round({base} * {pct} / 100, 2)"
                val = safe_dsl_calc(expr)
                q = f"Calculate {pct}% of {base}."
                ans = f"{pct}% of {base} is {val}."
            else:
                a = rng.randint(2, 9)
                x_val = rng.randint(2, 20)
                b = rng.randint(1, 25)
                c = a * x_val - b
                expr = f"solve({a} * x - {b} - ({c}), x)"
                val = safe_dsl_calc(expr)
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
        records.append((f"doc_calc_{kind}", turns))
    return records


def load_cached_public_tool_files(repo_root: Path = REPO_ROOT) -> dict[str, list[Path]]:
    paths = load_local_paths(repo_root)
    if paths.hf_cache_dir is None or not paths.hf_cache_dir.exists():
        return {}
    manifest = load_yaml(repo_root / "configs" / "datasets.yaml")
    out: dict[str, list[Path]] = {}
    for name, spec in manifest.get("tools_and_sft", {}).items():
        repo_dir = paths.hf_cache_dir / spec["repo"]
        out[name] = sorted(repo_dir.glob(spec["glob"])) if repo_dir.exists() else []
    return out
