"""Rich-powered terminal renderer for coregrad research client (thinking, coregrad-DSL, retrieval & citations)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from coregrad.tokenizer.special_tokens import (
    CALL_END,
    CALL_START,
    CITE_END,
    CITE_START,
    RESULT_END,
    RESULT_START,
    THINK_END,
    THINK_START,
    USER_END,
)
from coregrad.tools.rollout import RolloutTrace

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    _HAS_RICH = True
except ImportError:  # pragma: no cover
    _HAS_RICH = False

_STEP_RE = re.compile(
    rf"(?P<think>{re.escape(THINK_START)}.*?{re.escape(THINK_END)})"
    rf"|(?P<call>{re.escape(CALL_START)}.*?{re.escape(CALL_END)})"
    rf"|(?P<result>{re.escape(RESULT_START)}.*?{re.escape(RESULT_END)})",
    re.DOTALL,
)
_CITE_TAG_RE = re.compile(rf"{re.escape(CITE_START)}([^<]+){re.escape(CITE_END)}")


@dataclass(frozen=True)
class TraceStep:
    kind: str  # "think" | "tool"
    content: str
    result: str | None = None
    tool_name: str = ""


def _infer_tool_name(call_text: str) -> str:
    head = call_text.strip().split("(", 1)[0].strip()
    return head or "tool"


def parse_rollout_steps(rendered_text: str) -> list[TraceStep]:
    """Parse chronological <|think|>, <|call|>, and <|result|> turns from RolloutTrace.rendered_text."""
    body = rendered_text.rsplit(USER_END, 1)[-1] if USER_END in rendered_text else rendered_text
    steps: list[TraceStep] = []
    pending_call: tuple[str, str] | None = None

    for m in _STEP_RE.finditer(body):
        if m.group("think") is not None:
            if pending_call is not None:
                steps.append(TraceStep(kind="tool", content=pending_call[0], tool_name=pending_call[1]))
                pending_call = None
            txt = m.group("think")[len(THINK_START) : -len(THINK_END)].strip()
            if txt:
                steps.append(TraceStep(kind="think", content=txt))
        elif m.group("call") is not None:
            if pending_call is not None:
                steps.append(TraceStep(kind="tool", content=pending_call[0], tool_name=pending_call[1]))
            call_str = m.group("call")[len(CALL_START) : -len(CALL_END)].strip()
            pending_call = (call_str, _infer_tool_name(call_str))
        elif m.group("result") is not None:
            res_str = m.group("result")[len(RESULT_START) : -len(RESULT_END)].strip()
            if pending_call is not None:
                steps.append(
                    TraceStep(kind="tool", content=pending_call[0], result=res_str, tool_name=pending_call[1])
                )
                pending_call = None
            else:
                steps.append(TraceStep(kind="tool", content="", result=res_str, tool_name="result"))

    if pending_call is not None:
        steps.append(TraceStep(kind="tool", content=pending_call[0], tool_name=pending_call[1]))
    return steps


def format_citations_plain(answer: str) -> str:
    """Replace <|cite|>id<|/cite|> markers with clean [id] badges for terminal display."""
    return _CITE_TAG_RE.sub(r"[\1]", answer)


def _format_tool_result_lines(result_text: str) -> list[str]:
    """Pretty-format JSON search hits or compact scalar calc/DSL results."""
    stripped = result_text.strip()
    if stripped.startswith(("[", "{")):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, list):
                if not obj:
                    return ["(no matching passages)"]
                lines: list[str] = []
                for item in obj[:5]:
                    if isinstance(item, dict) and "doc_id" in item:
                        did = item.get("doc_id", "?")
                        title = str(item.get("title", "")).strip()
                        txt = " ".join(str(item.get("text", "")).split())[:140]
                        lines.append(f"[{did}] {title}: {txt}")
                    else:
                        lines.append(str(item)[:180])
                return lines
            if isinstance(obj, dict) and "doc_id" in obj:
                did = obj.get("doc_id", "?")
                title = str(obj.get("title", "")).strip()
                txt = " ".join(str(obj.get("text", "")).split())[:220]
                return [f"[{did}] {title}: {txt}"]
        except json.JSONDecodeError:
            pass
    return [stripped[:280]]


class ResearchTUI:
    """Rich terminal UI (with automatic plain-text fallback) for the coregrad research client."""

    def __init__(self, *, plain: bool = False, console: Any | None = None) -> None:
        self.use_rich = (not plain) and _HAS_RICH
        self.console = console if console is not None else (Console() if self.use_rich else None)

    def print_banner(
        self,
        *,
        model_name: str,
        params_m: float,
        is_byte: bool,
        device: str,
        mode_tag: str,
        index_tag: str,
    ) -> None:
        if not self.use_rich:
            print(
                f"coregrad research client | {model_name} ({params_m:.1f}M, "
                f"{'UTF-8 Byte' if is_byte else 'BPE'}) on {device} | mode={mode_tag} | index={index_tag}"
            )
            print(
                "Type a question in any supported language, or /help for commands "
                "(/think, /trace, /sources, /search, /docs, /calc, /examples, /quit)."
            )
            return

        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan")
        grid.add_column()
        grid.add_row("Model", f"[bold]{model_name}[/bold]  ({params_m:.1f}M, {'UTF-8 Byte' if is_byte else 'BPE'}) on [green]{device}[/green]")
        grid.add_row("Mode", f"{mode_tag}   |   [bold]Index:[/bold] {index_tag}")
        grid.add_row(
            "Commands",
            "[dim]/think  /trace  /sources  /search <q>  /docs [f]  /calc <dsl>  /examples  /help  /quit[/dim]",
        )
        self.console.print(Panel(grid, title="[bold white]coregrad Multilingual Research Client[/bold white]", border_style="cyan"))

    def print_info(self, message: str, *, style: str = "dim") -> None:
        if not self.use_rich:
            print(message)
            return
        self.console.print(f"[{style}]{message}[/{style}]")

    def print_help(self) -> None:
        rows = [
            ("/think", "Toggle displaying the model's <|think|> reasoning trace"),
            ("/trace", "Toggle displaying <|call|> tool & coregrad-DSL interactions"),
            ("/sources", "Inspect full retrieved/cited passages from the last answer"),
            ("/search <query>", "Run hybrid EmbeddingGemma 2 + script-aware BM25 search directly"),
            ("/docs [filter]", "List documents in the mounted Markdown index"),
            ("/calc <expr>", "Evaluate any coregrad-DSL expression directly in the sandbox"),
            ("/examples", "Show ready-to-paste multilingual sample queries"),
            ("/help", "Show this command reference"),
            ("/quit", "Exit the research client (also: exit, quit, :q)"),
        ]
        if not self.use_rich:
            print("Commands:")
            for cmd, desc in rows:
                print(f"  {cmd:18s} {desc}")
            return
        tbl = Table(title="Research Client Commands", border_style="cyan", show_header=True, header_style="bold cyan")
        tbl.add_column("Command", style="bold yellow", no_wrap=True)
        tbl.add_column("Description")
        for cmd, desc in rows:
            tbl.add_row(cmd, desc)
        self.console.print(tbl)

    def print_docs(self, docs: list[dict[str, str]]) -> None:
        if not docs:
            self.print_info("[docs] No matching documents.")
            return
        if not self.use_rich:
            for d in docs:
                print(f"  {d['doc_id']}  {d['title']}")
            return
        tbl = Table(title=f"Indexed Documents ({len(docs)} shown)", border_style="blue")
        tbl.add_column("doc_id", style="bold cyan", no_wrap=True)
        tbl.add_column("Title")
        for d in docs:
            tbl.add_row(d["doc_id"], d["title"])
        self.console.print(tbl)

    def print_search_hits(self, hits: list[Any]) -> None:
        if not hits:
            self.print_info("[search] No hits.")
            return
        if not self.use_rich:
            for h in hits:
                snip = h.text.replace("\n", " ").strip()[:240]
                print(f"  [{h.doc_id}] ({h.score:.4f}) {h.title}: {snip}")
            return
        tbl = Table(title="Hybrid Search Results", border_style="blue", show_lines=True)
        tbl.add_column("doc_id", style="bold cyan", no_wrap=True)
        tbl.add_column("Score", style="magenta", justify="right", no_wrap=True)
        tbl.add_column("Title", style="bold")
        tbl.add_column("Excerpt")
        for h in hits:
            snip = " ".join(h.text.split())[:220]
            tbl.add_row(h.doc_id, f"{h.score:.4f}", h.title, snip)
        self.console.print(tbl)

    def print_sources(self, items: list[dict[str, Any]]) -> None:
        if not items:
            self.print_info("[sources] No documents were retrieved or cited on the last turn.")
            return
        if not self.use_rich:
            for item in items:
                if "error" in item:
                    print(f"  [{item['doc_id']}] {item['error']}")
                else:
                    snip = " ".join(str(item["text"]).split())[:360]
                    print(f"  [{item['doc_id']}] {item['title']}: {snip}")
            return
        tbl = Table(title="Retrieved / Cited Sources", border_style="cyan", show_lines=True)
        tbl.add_column("doc_id", style="bold cyan", no_wrap=True)
        tbl.add_column("Title", style="bold")
        tbl.add_column("Passage Excerpt")
        for item in items:
            if "error" in item:
                tbl.add_row(str(item.get("doc_id", "?")), "[red]error[/red]", str(item["error"]))
            else:
                snip = " ".join(str(item["text"]).split())[:360]
                tbl.add_row(str(item["doc_id"]), str(item["title"]), snip)
        self.console.print(tbl)

    def print_examples(self, questions: list[dict[str, str]]) -> None:
        if not self.use_rich:
            print("Sample queries:")
            for item in questions[:9]:
                lang = item.get("lang", item.get("title", "ex"))
                print(f"  [{lang:4s}] {item['question']}")
            return
        tbl = Table(title="Sample Multilingual Queries", border_style="green")
        tbl.add_column("Lang", style="bold green", no_wrap=True)
        tbl.add_column("Question")
        for item in questions[:9]:
            lang = item.get("lang", item.get("title", "ex"))
            tbl.add_row(lang, item["question"])
        self.console.print(tbl)

    def render_trace(
        self,
        trace: RolloutTrace,
        *,
        show_think: bool = True,
        show_trace: bool = True,
        show_question: bool = False,
    ) -> None:
        """Render a complete agent turn (thinking, tool/DSL calls & results, final cited answer)."""
        steps = parse_rollout_steps(trace.rendered_text)

        if not self.use_rich:
            if show_question:
                print(f"Question : {trace.question}")
            for st in steps:
                if st.kind == "think" and show_think:
                    print(f"[think] {st.content}")
                elif st.kind == "tool" and show_trace:
                    print(f"[call]  {st.content}")
                    if st.result is not None:
                        for ln in _format_tool_result_lines(st.result):
                            print(f"[res]   {ln}")
            print(f"coregrad> {format_citations_plain(trace.final_answer)}")
            if trace.cited_doc_ids:
                print(f"[citations] {', '.join(sorted(set(trace.cited_doc_ids)))}  (type /sources to inspect)")
            return

        if show_question:
            self.console.print(Panel(trace.question, title="[bold]Question[/bold]", border_style="white"))

        step_num = 0
        for st in steps:
            if st.kind == "think" and show_think:
                self.console.print(
                    Panel(
                        Text(st.content, style="italic dim"),
                        title="[cyan]Thinking[/cyan]",
                        border_style="dim cyan",
                        padding=(0, 1),
                    )
                )
            elif st.kind == "tool" and show_trace:
                step_num += 1
                is_dsl = st.tool_name == "calc"
                title = f"[bold yellow]{'coregrad-DSL / calc' if is_dsl else f'Tool · {st.tool_name}'} (#{step_num})[/bold yellow]"
                body = Text()
                if st.content:
                    body.append("call   ", style="bold yellow")
                    body.append(st.content, style="bold white" if is_dsl else "white")
                if st.result is not None:
                    res_lines = _format_tool_result_lines(st.result)
                    body.append("\nresult ", style="bold green")
                    body.append(res_lines[0], style="green" if is_dsl else "dim white")
                    for extra in res_lines[1:]:
                        body.append(f"\n       {extra}", style="dim white")
                self.console.print(Panel(body, title=title, border_style="yellow", padding=(0, 1)))

        # Build styled final answer with highlighted citation badges
        ans_text = Text()
        pos = 0
        raw_ans = trace.final_answer
        for m in _CITE_TAG_RE.finditer(raw_ans):
            if m.start() > pos:
                ans_text.append(raw_ans[pos : m.start()])
            ans_text.append(f"[{m.group(1)}]", style="bold cyan")
            pos = m.end()
        if pos < len(raw_ans):
            ans_text.append(raw_ans[pos:])

        cites = sorted(set(trace.cited_doc_ids))
        subtitle = f"[dim]citations: {', '.join(cites)} · /sources to inspect[/dim]" if cites else None
        self.console.print(
            Panel(
                ans_text,
                title="[bold green]coregrad[/bold green]",
                subtitle=subtitle,
                border_style="green",
                padding=(0, 1),
            )
        )
