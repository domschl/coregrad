"""Unit tests for the Rich-powered coregrad research client TUI and rollout trace parser."""

from __future__ import annotations

import io

from rich.console import Console

from pyrenoia.app.tui import ResearchTUI, format_citations_plain, parse_rollout_steps
from pyrenoia.tools.rollout import RolloutTrace


def _sample_trace() -> RolloutTrace:
    rendered = (
        "<|system|>sys<|/system|><|user|>How many years apart were Book A and Book B?<|/user|>"
        "<|assistant|><|think|>I need to search for both books, then subtract their years using pyrenoia-DSL.<|/think|>"
        '<|call|>search(query="Book A Book B", k=2)<|/call|>'
        '<|result|>[{"doc_id": "d1042", "title": "Chronicle", "span": [0, 50], "text": "Book A appeared in 1916 and Book B in 1876."}]<|/result|>'
        '<|call|>calc(expr="1916 - 1876")<|/call|>'
        "<|result|>40<|/result|>"
        "<|think|>1916 minus 1876 is 40 years.<|/think|>"
        "They were published 40 years apart <|cite|>d1042<|/cite|>.<|assistant_end|>"
    )
    return RolloutTrace(
        question="How many years apart were Book A and Book B?",
        full_ids=[],
        assistant_mask=[],
        rendered_text=rendered,
        final_answer="They were published 40 years apart <|cite|>d1042<|/cite|>.",
        tool_calls_raw=['search(query="Book A Book B", k=2)', 'calc(expr="1916 - 1876")'],
        tool_calls_valid=2,
        tool_calls_total=2,
        retrieved_doc_ids={"d1042"},
        cited_doc_ids=["d1042"],
    )


def test_parse_rollout_steps_extracts_think_search_and_dsl_in_order() -> None:
    steps = parse_rollout_steps(_sample_trace().rendered_text)
    assert [s.kind for s in steps] == ["think", "tool", "tool", "think"]
    assert "pyrenoia-DSL" in steps[0].content
    assert steps[1].tool_name == "search"
    assert steps[1].result is not None and "d1042" in steps[1].result
    assert steps[2].tool_name == "calc"
    assert steps[2].result == "40"
    assert "40 years" in steps[3].content


def test_rich_tui_renders_thinking_dsl_retrieval_and_citation_badges() -> None:
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=100)
    tui = ResearchTUI(plain=False, console=console)
    tui.render_trace(_sample_trace(), show_think=True, show_trace=True, show_question=True)
    out = buf.getvalue()
    assert "Thinking" in out
    assert "Tool · search" in out
    assert "pyrenoia-DSL / calc" in out
    assert "1916 - 1876" in out
    assert "40" in out
    assert "[d1042]" in out
    assert "<|cite|>" not in out


def test_format_citations_plain() -> None:
    assert format_citations_plain("Found in <|cite|>doc_07<|/cite|>.") == "Found in [doc_07]."


def test_rollout_loop_guard_resets_across_think_and_breaks_runaway_loops() -> None:
    """Verify per-segment n-gram loop guard preserves <|think|> -> <|assistant|> entity names while breaking loops."""
    from types import SimpleNamespace

    import torch

    from pyrenoia.tokenizer import ByteTokenizer
    from pyrenoia.tools.rollout import run_agent_rollout

    tok = ByteTokenizer()

    class _ScriptedModel:
        def __init__(self, script_ids: list[int], fallback_id: int) -> None:
            self.cfg = SimpleNamespace(max_seq_len=2048)
            self._script = script_ids
            self._fallback = fallback_id
            self._idx = 0

        def eval(self) -> None:
            return None

        def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            logits = torch.full((1, x.size(1), tok.vocab_size), -10.0)
            target = self._script[self._idx] if self._idx < len(self._script) else self._fallback
            self._idx += 1
            logits[0, -1, target] = 10.0
            logits[0, -1, self._fallback] = 5.0
            return logits, None

    # 1) Phrase > 24 bytes repeated from <|think|> into <|assistant|> must NEVER be truncated
    text = (
        "<|think|>The Silverton Optics Institute was founded in 1850.<|/think|>"
        "<|assistant|>Edmund was at the Silverton Optics Institute, founded in 1850.<|/assistant|><|eos|>"
    )
    ids = tok.encode(text, add_bos=False, add_eos=False)
    tr1 = run_agent_rollout(_ScriptedModel(ids, tok.eos_id), tok, "q", None, torch.device("cpu"))
    assert "Silverton Optics Institute, founded in 1850." in tr1.final_answer

    # 2) Runaway repetition inside <|assistant|> must be broken by fallback (<|eos|>) after 2 occurrences
    loop_unit = " = 1 * (1 - (1/2)^n) / (1 - (1/2)^n)"
    loop_text = "<|assistant|>S" + loop_unit * 8
    loop_ids = tok.encode(loop_text, add_bos=False, add_eos=False)
    tr2 = run_agent_rollout(_ScriptedModel(loop_ids, tok.eos_id), tok, "q", None, torch.device("cpu"))
    assert tr2.final_answer.count(loop_unit) <= 3

