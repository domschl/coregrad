"""Unit tests for script-aware multilingual BM25, FTS5 hybrid indexing, and demo library."""

from __future__ import annotations

from pathlib import Path

from coregrad.app.demo import MULTILINGUAL_DEMO_ARTICLES, build_multilingual_demo_library
from coregrad.tools.retriever import (
    Document,
    HybridMarkdownIndex,
    InMemoryBM25Retriever,
    _tokenize_bm25,
    chunk_markdown_text,
)

_LANG_QUERIES: tuple[tuple[str, str], ...] = (
    ("Voyager 1 Space Probe", "Voyager heliopause astronomical units"),
    ("Mont Blanc und die Alpen", "Höhe Mont Blanc Tunnel"),
    ("Marie Curie et la radioactivité", "Marie Curie prix Nobel radium"),
    ("Bibliotheca Alexandrina", "Eratosthenes circumferentiam stadia"),
    ("Ἀρχιμήδης ὁ Συρακούσιος", "Ἀρχιμήδης κύκλου μέτρησις"),
    ("محمد بن موسى الخوارزمي", "الخوارزمي الجبر والمقابلة"),
    ("आर्यभटः तथा आर्यभटीयम्", "आर्यभटः आर्यभटीयम् श्लोकाः"),
    ("ལྷ་ས་དང་པོ་ཏ་ལ།", "ལྷ་སའི་མཚོ་ངོས་མཐོ་ཚད"),
    ("长江与中国水系", "长江全长多少公里发源"),
)


def test_script_aware_tokenizer_non_empty_all_scripts() -> None:
    samples = [
        "Höhe Mont Blanc",
        "Ἀρχιμήδης πολύτροπον",
        "الخوارزمي الجبر",
        "आर्यभटः श्लोकाः",
        "ལྷ་ས་དང་པོ་ཏ་ལ།",
        "长江全长约6300公里",
    ]
    for s in samples:
        toks = _tokenize_bm25(s, drop_stopwords=True, include_folded=True)
        assert len(toks) >= 2, f"Expected >=2 tokens for {s!r}, got {toks}"
    # Verify CJK bigrams and Tibetan syllables are generated
    zh_toks = _tokenize_bm25("长江全长", drop_stopwords=True)
    assert "长江" in zh_toks and "全长" in zh_toks
    bo_toks = _tokenize_bm25("ལྷ་ས་མཐོ་ཚད།", drop_stopwords=True)
    assert "ལྷ" in bo_toks and "ལྷས" in bo_toks


def test_in_memory_bm25_top1_all_9_languages() -> None:
    docs = [
        Document(doc_id=f"d{i:03d}", title=title, text=body)
        for i, (_fn, title, body) in enumerate(MULTILINGUAL_DEMO_ARTICLES, start=1)
    ]
    ret = InMemoryBM25Retriever(docs)
    for expected_title, query in _LANG_QUERIES:
        hits = ret.search(query, k=3)
        assert hits, f"No BM25 hits for query {query!r}"
        assert hits[0].title == expected_title, f"Query {query!r}: got {hits[0].title!r}, want {expected_title!r}"


def test_sqlite_fts5_hybrid_index_top1_all_9_languages(tmp_path: Path) -> None:
    demo_dir = build_multilingual_demo_library(tmp_path / "demo_md")
    idx_dir = tmp_path / "demo_idx"
    idx = HybridMarkdownIndex(idx_dir, embedder=None)
    try:
        stats = idx.index_markdown_directory(demo_dir, chunk_chars=1000, english_only=False)
        assert stats["docs"] == len(MULTILINGUAL_DEMO_ARTICLES)
        assert stats["chunks"] >= len(MULTILINGUAL_DEMO_ARTICLES)
        meta = idx.load_meta()
        assert meta["docs"] == len(MULTILINGUAL_DEMO_ARTICLES)

        for expected_title, query in _LANG_QUERIES:
            hits = idx.search(query, k=3)
            assert hits, f"No FTS5 hits for query {query!r}"
            assert hits[0].title == expected_title, (
                f"FTS5 query {query!r}: got {hits[0].title!r}, want {expected_title!r}"
            )
    finally:
        idx.close()


def test_multilingual_sentence_chunking() -> None:
    zh_text = ("长江发源于青藏高原唐古拉山脉。" * 40).strip()
    chunks = chunk_markdown_text(zh_text, chunk_chars=120, overlap_chars=20)
    assert len(chunks) >= 3
    assert chunks[0][2].endswith("。")
