"""Unit tests for Stage 3.3 HTML-to-Markdown cleaning and private corpus adaptation pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from pyrenoia.app.adapt import build_mixture_spec, prepare_private_corpus
from pyrenoia.data.markdown_clean import clean_markdown_html
from pyrenoia.tools.retriever import HybridMarkdownIndex


def test_clean_markdown_html_strips_styling_preserves_scripts_and_protocol() -> None:
    raw = (
        "---\nauthors:\n- Example Author\nconverter_version: docling-1.0\n---\n\n"
        '<div class="page"><h3><span style="color:#141413">Chapter One</span></h3>'
        '<style>.x{color:red}</style><svg><path d="M0 0"/></svg><!-- image -->'
        '<p>Hello &amp; welcome <span style="background-color:#fff">world</span>! '
        'Math: a < b and x > 0. Protocol: <|call|>calc(expr="1+1")<|/call|>.</p>'
        '<p><span>ལྷ་ས་ནི་བོད་ཀྱི་རྒྱལ་ས་ཡིན།</span> <span>长江全长约6300公里。</span></p>'
        '<img src="data:image/png;base64,AAAA"/></div>'
    )
    cleaned = clean_markdown_html(raw)
    assert "### Chapter One" in cleaned
    assert "Hello & welcome world!" in cleaned
    assert "a < b and x > 0" in cleaned
    assert '<|call|>calc(expr="1+1")<|/call|>' in cleaned
    assert "ལྷ་ས་ནི་བོད་ཀྱི་རྒྱལ་ས་ཡིན།" in cleaned
    assert "长江全长约6300公里。" in cleaned
    for forbidden in ("<span", "<div", "<style", "<svg", "<!--", "<img", "color:red", "converter_version"):
        assert forbidden not in cleaned


def test_prepare_private_corpus_end_to_end(tmp_path: Path) -> None:
    books = tmp_path / "books"
    books.mkdir()
    # Write 8 diverse HTML-styled Markdown files + 1 exact duplicate
    for i in range(6):
        (books / f"book_{i:02d}.md").write_text(
            f'<div><h1>Book Title {i}</h1><p><span style="color:#111">'
            + f"This is a detailed paragraph about astronomy, optics, and history number {i}. " * 12
            + "</span></p></div>\n",
            encoding="utf-8",
        )
    # Exact duplicate of book_00
    (books / "book_dup.md").write_text((books / "book_00.md").read_text(encoding="utf-8"), encoding="utf-8")
    # Tibetan & Chinese styled Markdown books
    (books / "tibetan_01.md").write_text(
        "<div><h1>ལྷ་ས་དང་པོ་ཏ་ལ།</h1><p><span>"
        + "ལྷ་ས་ནི་བོད་ཀྱི་རྒྱལ་ས་ཡིན་ཞིང་མཚོ་ངོས་ལས་མཐོ་ཚད་སྨི་ 3656 ཡོད། " * 12
        + "</span></p></div>\n",
        encoding="utf-8",
    )
    (books / "chinese_01.md").write_text(
        "<div><h1>长江水系</h1><p><span>"
        + "长江全长约6300公里，发源于青藏高原唐古拉山脉，流经多个省级行政区并注入东海。" * 12
        + "</span></p></div>\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "private_out"
    stats = prepare_private_corpus(
        books,
        "test_books",
        val_fraction=0.20,
        max_qa=20,
        clean_html=True,
        anchor_shards_dir=tmp_path / "no_anchors",
        base_sft_jsonl=tmp_path / "no_sft.jsonl",
        out_root=out_dir,
        seed=42,
    )
    assert stats["files_scanned"] == 9
    assert stats["docs_deduped"] == 1
    assert int(stats["docs_train"]) >= 6
    assert int(stats["docs_val"]) >= 1
    assert float(stats["html_reduction_pct"]) > 0.0

    # Verify uint16 UTF-8 shard format
    tr_bin = out_dir / "shards" / "private" / "train_0000.bin"
    va_bin = out_dir / "shards" / "private" / "val_0000.bin"
    assert tr_bin.exists() and va_bin.exists()
    tr_arr = np.fromfile(tr_bin, dtype=np.uint16)
    assert len(tr_arr) == int(stats["train_tokens"])
    assert int(tr_arr.max()) < 288

    # Verify generated domain RAG citations match retrieved doc_ids 100%
    doc_re = re.compile(r'"doc_id"\s*:\s*"([^"]+)"')
    cite_re = re.compile(r"<\|cite\|>([^<]+)<\|/cite\|>")
    qa_path = out_dir / "sft" / "private_qa.jsonl"
    qa_lines = [ln for ln in qa_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(qa_lines) >= 3
    for ln in qa_lines:
        obj = json.loads(ln)
        retr: set[str] = set()
        for t in obj["turns"]:
            if t["role"] == "result":
                retr.update(doc_re.findall(t["content"]))
            elif t["role"] == "assistant":
                for cid in cite_re.findall(t["content"]):
                    assert cid in retr

    # Verify HybridMarkdownIndex strips HTML when indexing
    idx = HybridMarkdownIndex(tmp_path / "rag_idx", embedder=None)
    try:
        idx.index_markdown_directory(books, clean_html=True)
        hits = idx.search("astronomy optics", k=2)
        assert hits and "<span" not in hits[0].text
    finally:
        idx.close()


def test_build_mixture_spec_weights_sum_to_one() -> None:
    spec = build_mixture_spec(0.50, ["en", "de", "bo", "zh", "code"])
    weights = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in spec.split(",")}
    assert abs(weights["private"] - 0.50) < 1e-3
    assert abs(sum(weights.values()) - 1.0) < 1e-2
