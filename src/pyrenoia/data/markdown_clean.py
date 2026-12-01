"""Fast, zero-dependency HTML-to-clean-Markdown normalizer for real-world book/web Markdown exports."""

from __future__ import annotations

import html
import re
import unicodedata

# Strip leading YAML frontmatter blocks (e.g. Calibre / Obsidian / Pandoc metadata)
_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*(?:\n|\Z)", re.DOTALL)
# Strip non-content blocks first (case-insensitive, multiline)
_DROP_BLOCK_RE = re.compile(
    r"<(script|style|svg|noscript|iframe|object|embed)\b[^>]*>.*?</\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_DATA_URI_RE = re.compile(r"data:[a-zA-Z0-9/+.-]+;base64,[A-Za-z0-9+/=]{32,}")
_IMG_TAG_RE = re.compile(r"<(?:img|image|source|meta|link|hr)\b[^>]*/?>", re.IGNORECASE)
_MD_DATA_IMG_RE = re.compile(r"!\[[^\]]*\]\(data:[^)]+\)")

# Structural HTML tags -> clean Markdown equivalents
_HEADING_RE = re.compile(r"<h([1-6])\b[^>]*>(.*?)</h\1\s*>", re.IGNORECASE | re.DOTALL)
_LI_OPEN_RE = re.compile(r"<li\b[^>]*>", re.IGNORECASE)
_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_BLOCK_TAG_RE = re.compile(
    r"</?(?:p|div|section|article|header|footer|aside|main|nav|blockquote|ul|ol|dl|dt|dd|tr|table|thead|tbody|tfoot|figure|figcaption|pre)\b[^>]*>",
    re.IGNORECASE,
)
_CELL_SEP_RE = re.compile(r"</(?:td|th)\s*>", re.IGNORECASE)
# Remaining inline HTML tags (<span>, <a>, <font>, <em>, <strong>, <sup>, <sub>, etc.)
# Guard against stripping coregrad protocol tags (<|...|>) or math comparisons (a < b > c)
_INLINE_HTML_RE = re.compile(r"</?[a-zA-Z][a-zA-Z0-9:-]*(?:\s+[^<>]*)?/?>")

_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def _heading_repl(match: re.Match[str]) -> str:
    level = int(match.group(1))
    inner = _INLINE_HTML_RE.sub("", match.group(2))
    inner = " ".join(inner.split()).strip()
    if not inner:
        return "\n"
    return f"\n\n{'#' * level} {inner}\n\n"


def clean_markdown_html(text: str) -> str:
    """Strip inline HTML styling/wrappers from Markdown while preserving prose, headings, and Unicode scripts.

    Safe on all UTF-8 scripts (Latin, Greek, Arabic, Devanagari, Tibetan, CJK) using NFC normalization
    and preserves coregrad special tokens (<|...|>) and mathematical inequalities.
    """
    if not text:
        return ""

    out = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    if out.startswith("---"):
        out = _FRONTMATTER_RE.sub("", out)
    if "<" in out:
        out = _DROP_BLOCK_RE.sub("\n", out)
        out = _COMMENT_RE.sub("", out)
        out = _IMG_TAG_RE.sub("", out)
        out = _HEADING_RE.sub(_heading_repl, out)
        out = _BR_RE.sub("\n", out)
        out = _LI_OPEN_RE.sub("\n- ", out)
        out = _CELL_SEP_RE.sub(" | ", out)
        out = _BLOCK_TAG_RE.sub("\n\n", out)
        out = _INLINE_HTML_RE.sub("", out)

    if "data:" in out:
        out = _MD_DATA_IMG_RE.sub("", out)
        out = _DATA_URI_RE.sub("", out)

    if "&" in out:
        out = html.unescape(out)

    # Normalize non-breaking spaces and NFC Unicode without collapsing meaningful script marks
    out = out.replace("\u00a0", " ").replace("\u200b", "")
    out = unicodedata.normalize("NFC", out)

    # Clean per-line trailing/redundant horizontal whitespace while keeping Markdown structure
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in out.split("\n")]
    out = "\n".join(lines)
    out = _BLANK_LINES_RE.sub("\n\n", out)
    return out.strip()
