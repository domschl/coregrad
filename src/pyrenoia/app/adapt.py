"""Stage 3.3: Private multilingual Markdown corpus adaptation pipeline (add -> train -> eval -> chat).

Strictly local / gitignored workflow under data/private/<name>/ and runs/<run_name>/.
Cleans HTML-styled Markdown exports, packs UTF-8 uint16 byte shards with document-level
train/val splits, links public anchor shards without duplicating disk space, generates
same-script grounded RAG/citation SFT traces, and verifies domain gain vs. anchor retention.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from pyrenoia.app.cli import resolve_default_checkpoint
from pyrenoia.config import REPO_ROOT, load_local_paths
from pyrenoia.data.markdown_clean import clean_markdown_html
from pyrenoia.eval import evaluate_validation_bpb
from pyrenoia.model import load_checkpoint_model_and_tokenizer
from pyrenoia.tokenizer import ByteTokenizer
from pyrenoia.tokenizer.special_tokens import CITE_END, CITE_START
from pyrenoia.tools import DEFAULT_SYSTEM_PROMPT, Turn, format_tool_call
from pyrenoia.tools.retriever import _tokenize_bm25, chunk_markdown_text

_SCRIPT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("zh", re.compile(r"[\u4e00-\u9fff]")),
    ("bo", re.compile(r"[\u0f00-\u0fff]")),
    ("sa", re.compile(r"[\u0900-\u097f]")),
    ("ar", re.compile(r"[\u0600-\u06ff]")),
    ("grc", re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")),
    ("cyr", re.compile(r"[\u0400-\u04ff]")),
    ("lat", re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")),
)

# Public 12-domain anchor weights (sum = 1.0); scaled by (1 - private_weight) during continual training.
DEFAULT_ANCHOR_WEIGHTS: dict[str, float] = {
    "en": 0.14,
    "code": 0.15,
    "finemath": 0.10,
    "cosmo": 0.10,
    "de": 0.07,
    "fr": 0.07,
    "bo": 0.07,
    "la": 0.06,
    "grc": 0.06,
    "ar": 0.06,
    "sa": 0.06,
    "zh": 0.06,
}

_QA_TEMPLATES: dict[str, dict[str, str]] = {
    "lat": {
        "q_title": "What do the documents say about {topic}?",
        "q_kw": "Find details in the library regarding {kw} ({topic}).",
        "ans": "According to the documents, {excerpt} {cite}.",
        "abstain_q": "What is the archival record code for {fake} in {topic}?",
        "abstain_ans": "I could not find the answer to that question in the available documents.",
    },
    "bo": {
        "q_title": "ཡིག་ཆའི་ནང་ {topic} སྐོར་ཅི་ཞིག་བཀོད་ཡོད།",
        "q_kw": "དཔེ་མཛོད་ནང་ {kw} སྐོར་གྱི་གནས་ཚུལ་འཚོལ་རོགས།",
        "ans": "རྙེད་པའི་ཡིག་ཆ་ལྟར་ན་ {excerpt} {cite}།",
        "abstain_q": "ཡིག་ཆའི་ནང་ {fake} ཡི་གསང་བའི་ཨང་གྲངས་ཅི་ཡིན།",
        "abstain_ans": "རྙེད་པའི་ཡིག་ཆའི་ནང་དྲི་བ་འདིའི་ལན་མེད།",
    },
    "zh": {
        "q_title": "文档中关于“{topic}”记载了什么内容？",
        "q_kw": "请检索资料库中与 {kw} 相关的内容。",
        "ans": "根据检索到的文档，{excerpt} {cite}。",
        "abstain_q": "文档中 {fake} 的内部档案编号是多少？",
        "abstain_ans": "检索到的文档中没有包含该问题的答案。",
    },
    "sa": {
        "q_title": "ग्रन्थेषु {topic} विषये किम् उक्तम् अस्ति?",
        "q_kw": "ग्रन्थालये {kw} विषये विवरणं अन्विषतु।",
        "ans": "प्राप्तग्रन्थानुसारं {excerpt} {cite}।",
        "abstain_q": "ग्रन्थेषु {fake} इत्यस्य गुप्तसंकेतः कः?",
        "abstain_ans": "प्राप्तग्रन्थेषु अस्य प्रश्नस्य उत्तरं न विद्यते।",
    },
    "ar": {
        "q_title": "ماذا تذكر الوثائق حول {topic}؟",
        "q_kw": "ابحث في المكتبة عن معلومات تتعلق بـ {kw}.",
        "ans": "وفقاً للوثائق المسترجعة، {excerpt} {cite}.",
        "abstain_q": "ما هو الرمز السري لـ {fake} في الوثائق؟",
        "abstain_ans": "لا تحتوي الوثائق المسترجعة على إجابة لهذا السؤال.",
    },
    "grc": {
        "q_title": "Τί λέγουσι τὰ βιβλία περὶ {topic};",
        "q_kw": "Ζήτησον ἐν τοῖς βιβλίοις περὶ {kw}.",
        "ans": "Κατὰ τὰ εὑρεθέντα βιβλία, {excerpt} {cite}.",
        "abstain_q": "Τί ἐστι τὸ ἀπόρρητον σημεῖον τοῦ {fake};",
        "abstain_ans": "Τὰ βιβλία οὐκ ἔχουσιν ἀπόκρισιν πρὸς ταύτην τὴν ἐρώτησιν.",
    },
}


def detect_dominant_script(text: str) -> str:
    """Return dominant writing script tag (lat, bo, zh, sa, ar, grc, cyr) from a text slice."""
    sample = text[:8000]
    best_script = "lat"
    best_count = 0
    for tag, pat in _SCRIPT_PATTERNS:
        cnt = len(pat.findall(sample))
        if cnt > best_count:
            best_count = cnt
            best_script = tag
    return best_script


def _extract_title(cleaned_text: str, fallback_stem: str) -> str:
    for line in cleaned_text.splitlines()[:8]:
        stripped = line.strip()
        if stripped.startswith("#"):
            cand = stripped.lstrip("#").strip()
            if 2 <= len(cand) <= 120:
                return cand
    return fallback_stem.replace("_", " ").replace("-", " ").strip()[:100] or "Document"


def _sample_diverse_doc_id(rng: random.Random, used: set[str]) -> str:
    for _ in range(32):
        b = rng.randint(0, 4)
        if b == 0:
            cand = f"d{rng.randint(1, 999):03d}"
        elif b == 1:
            cand = f"d{rng.randint(1000, 9999):04d}"
        elif b == 2:
            cand = f"doc_{rng.randint(1, 9999):04d}"
        elif b == 3:
            cand = f"{rng.choice(('p', 'art', 'ref', 'src', 'k'))}{rng.randint(10, 9999)}"
        else:
            let = rng.choice("abcdefghjkmnpqrstuvwxyz")
            cand = f"{rng.choice(('id', 'sec', 'ch'))}_{let}{rng.randint(1, 999)}"
        if cand not in used:
            used.add(cand)
            return cand
    cand = f"d{rng.randint(10000, 99999)}"
    used.add(cand)
    return cand


def _pick_excerpt(snippet: str, max_chars: int = 240) -> str:
    """Extract a clean, complete leading sentence or clause from a passage for grounded QA."""
    flat = " ".join(snippet.split()).strip()
    if len(flat) <= max_chars:
        return flat
    for delim in (". ", "。", "། ", "།", "। ", "؟ "):
        idx = flat.find(delim, 60, max_chars)
        if idx != -1:
            return flat[: idx + len(delim)].strip()
    return flat[:max_chars].rsplit(" ", 1)[0].strip()


def _generate_private_rag_trajectories(
    train_passages: list[tuple[str, str, str]],
    *,
    max_qa: int,
    seed: int,
) -> list[str]:
    """Generate same-script grounded RAG + citation + abstention SFT trajectories from train passages.

    train_passages entries are (title, snippet, script_tag).
    """
    if len(train_passages) < 3 or max_qa <= 0:
        return []

    rng = random.Random(seed)
    pool_idx = list(range(len(train_passages)))
    rng.shuffle(pool_idx)
    n_gen = min(max_qa, len(pool_idx))
    out: list[str] = []

    for step in range(n_gen):
        idx = pool_idx[step]
        title, snippet, script = train_passages[idx]
        tpl = _QA_TEMPLATES.get(script, _QA_TEMPLATES["lat"])

        # Same-script query keywords directly from title + snippet (no English SQuAD title leak!)
        toks = _tokenize_bm25(f"{title} {snippet[:260]}", drop_stopwords=True)
        uniq_kw: list[str] = []
        for t in toks:
            if t not in uniq_kw and not t.isdigit():
                uniq_kw.append(t)
            if len(uniq_kw) >= 5:
                break
        if len(uniq_kw) < 2:
            continue
        kw_query = " ".join(uniq_kw[:4])

        # Sample 1-2 distractors from distinct passages
        used_ids: set[str] = set()
        gold_id = _sample_diverse_doc_id(rng, used_ids)
        dist_hits: list[dict[str, object]] = []
        for _ in range(rng.randint(1, 2)):
            d_idx = rng.randrange(len(train_passages))
            if d_idx == idx:
                d_idx = (idx + 1) % len(train_passages)
            d_title, d_snip, _ = train_passages[d_idx]
            d_id = _sample_diverse_doc_id(rng, used_ids)
            dist_hits.append({"doc_id": d_id, "title": d_title, "span": [0, len(d_snip)], "text": d_snip})

        turns: list[Turn] = [Turn("system", DEFAULT_SYSTEM_PROMPT)]
        is_abstain = (step % 7 == 0)
        if is_abstain:
            fake_code = f"ZQX-{rng.randint(1000, 9999)}"
            q = tpl["abstain_q"].format(fake=fake_code, topic=title)
            turns.append(Turn("user", q))
            turns.append(Turn("call", format_tool_call("search", query=f"{fake_code} {kw_query}", k=2)))
            turns.append(Turn("result", json.dumps(dist_hits, ensure_ascii=False)))
            turns.append(Turn("assistant", tpl["abstain_ans"]))
        else:
            q = (
                tpl["q_title"].format(topic=title)
                if step % 2 == 0
                else tpl["q_kw"].format(kw=kw_query, topic=title)
            )
            hits = [{"doc_id": gold_id, "title": title, "span": [0, len(snippet)], "text": snippet}, *dist_hits]
            rng.shuffle(hits)
            excerpt = _pick_excerpt(snippet)
            cite = f"{CITE_START}{gold_id}{CITE_END}"
            turns.append(Turn("user", q))
            turns.append(Turn("call", format_tool_call("search", query=kw_query, k=3)))
            turns.append(Turn("result", json.dumps(hits, ensure_ascii=False)))
            turns.append(Turn("assistant", tpl["ans"].format(topic=title, excerpt=excerpt, cite=cite)))

        rec = {"source": f"private-rag-{script}", "turns": [{"role": t.role, "content": t.content} for t in turns]}
        out.append(json.dumps(rec, ensure_ascii=False))
    return out


def prepare_private_corpus(
    markdown_dirs: Path | list[Path],
    corpus_name: str,
    *,
    val_fraction: float = 0.05,
    max_val_bytes: int = 16_000_000,
    max_qa: int = 8000,
    clean_html: bool = True,
    anchor_shards_dir: Path | None = None,
    base_sft_jsonl: Path | None = None,
    seed: int = 5330,
    out_root: Path | None = None,
) -> dict[str, object]:
    """Clean, deduplicate, split (95/5), and pack a private Markdown library into UTF-8 byte shards + SFT."""
    paths = load_local_paths()
    roots = [markdown_dirs] if isinstance(markdown_dirs, Path) else list(markdown_dirs)
    for r in roots:
        if not r.exists():
            raise FileNotFoundError(f"Markdown directory does not exist: {r}")

    corpus_dir = out_root or (paths.data_dir / "private" / corpus_name)
    shards_dir = corpus_dir / "shards"
    priv_dom_dir = shards_dir / "private"
    sft_dir = corpus_dir / "sft"
    priv_dom_dir.mkdir(parents=True, exist_ok=True)
    sft_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover all *.md files deterministically
    md_files: list[Path] = []
    for r in roots:
        md_files.extend(sorted(p for p in r.rglob("*.md") if p.is_file()))
    if not md_files:
        raise ValueError(f"No *.md files found under {roots}")

    rng = random.Random(seed)
    rng.shuffle(md_files)

    # Document-level 95/5 split (at least 1 val file if >=2 docs)
    n_val_target = max(1, round(len(md_files) * val_fraction)) if len(md_files) >= 2 else 0
    val_indices = set(range(n_val_target))

    tok = ByteTokenizer()
    eos_arr = np.array([tok.eos_id], dtype=np.uint16)

    seen_hashes: set[str] = set()
    script_counts: Counter[str] = Counter()
    raw_bytes_total = 0
    clean_bytes_total = 0
    docs_kept_train = 0
    docs_kept_val = 0
    docs_deduped = 0
    docs_empty = 0
    train_tokens = 0
    train_utf8_bytes = 0
    val_tokens = 0
    val_utf8_bytes = 0

    # Reservoir of train passages for domain-grounded RAG SFT (capped at 40k passages in RAM)
    passage_pool: list[tuple[str, str, str]] = []
    max_pool = max(max_qa * 3, 2000)

    train_bin = priv_dom_dir / "train_0000.bin"
    val_bin = priv_dom_dir / "val_0000.bin"

    with train_bin.open("wb") as f_tr, val_bin.open("wb") as f_va:
        for i, md_path in enumerate(md_files):
            raw = md_path.read_text(encoding="utf-8", errors="ignore")
            raw_bytes_total += len(raw.encode("utf-8", errors="ignore"))
            cleaned = clean_markdown_html(raw) if clean_html else raw.strip()
            if len(cleaned) < 64:
                docs_empty += 1
                continue

            digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                docs_deduped += 1
                continue
            seen_hashes.add(digest)

            enc = cleaned.encode("utf-8")
            n_b = len(enc)
            clean_bytes_total += n_b
            script = detect_dominant_script(cleaned)
            script_counts[script] += 1

            arr = np.frombuffer(enc, dtype=np.uint8).astype(np.uint16)
            is_val = (i in val_indices) and (val_tokens < max_val_bytes)
            if is_val:
                f_va.write(arr.tobytes())
                f_va.write(eos_arr.tobytes())
                val_tokens += len(arr) + 1
                val_utf8_bytes += n_b
                docs_kept_val += 1
            else:
                f_tr.write(arr.tobytes())
                f_tr.write(eos_arr.tobytes())
                train_tokens += len(arr) + 1
                train_utf8_bytes += n_b
                docs_kept_train += 1

                # Collect clean passages from train docs only for grounded RAG SFT
                if max_qa > 0:
                    title = _extract_title(cleaned, md_path.stem)
                    doc_chunks = chunk_markdown_text(cleaned[:40_000], chunk_chars=750, overlap_chars=100)
                    # Sample up to 4 informative chunks per book
                    for _s, _e, snip in doc_chunks[:12:3]:
                        if 140 <= len(snip) <= 900:
                            if len(passage_pool) < max_pool:
                                passage_pool.append((title, snip, script))
                            else:
                                r_idx = rng.randrange(docs_kept_train * 4 + 1)
                                if r_idx < max_pool:
                                    passage_pool[r_idx] = (title, snip, script)

    # Ensure val shard is non-empty even on tiny 1-doc test corpora
    if val_tokens == 0 and train_bin.stat().st_size > 0:
        val_bin.write_bytes(train_bin.read_bytes()[: min(train_bin.stat().st_size, 262_144)])
        val_tokens = val_bin.stat().st_size // 2
        val_utf8_bytes = val_tokens

    # 2. Build unified manifest.json + zero-copy symlinks to public anchor shards
    domains_manifest: dict[str, object] = {
        "private": {
            "train": {"tokens": train_tokens, "utf8_bytes": train_utf8_bytes, "shards": ["train_0000.bin"]},
            "val": {"tokens": val_tokens, "utf8_bytes": val_utf8_bytes, "shards": ["val_0000.bin"]},
            "source": f"local-markdown:{corpus_name}",
        }
    }
    anchor_dir = anchor_shards_dir or (paths.data_dir / "multilingual_stage1")
    linked_anchors: list[str] = []
    anchor_manifest_path = anchor_dir / "manifest.json"
    if anchor_manifest_path.exists():
        anchor_manifest = json.loads(anchor_manifest_path.read_text(encoding="utf-8"))
        for dom_name, dom_info in anchor_manifest.get("domains", {}).items():
            src_dom = anchor_dir / dom_name
            dst_dom = shards_dir / dom_name
            if not src_dom.exists():
                continue
            if dst_dom.is_symlink():
                dst_dom.unlink()
            if not dst_dom.exists():
                os.symlink(src_dom.resolve(), dst_dom)
            domains_manifest[dom_name] = dom_info
            linked_anchors.append(dom_name)

    shards_manifest = {
        "vocab_size": 288,
        "tokenizer": "utf8-byte-288",
        "domains": domains_manifest,
    }
    (shards_dir / "manifest.json").write_text(json.dumps(shards_manifest, indent=2), encoding="utf-8")

    # 3. Generate domain-grounded RAG SFT + merge with public Stage 2 polish SFT
    private_qa_lines = _generate_private_rag_trajectories(passage_pool, max_qa=max_qa, seed=seed + 17)
    private_qa_path = sft_dir / "private_qa.jsonl"
    private_qa_path.write_text("\n".join(private_qa_lines) + ("\n" if private_qa_lines else ""), encoding="utf-8")

    pub_sft = base_sft_jsonl or (paths.data_dir / "phase5_byte" / "sft_polish" / "train.jsonl")
    if not pub_sft.exists():
        pub_sft = paths.data_dir / "phase5_byte" / "sft" / "train.jsonl"

    merged_lines = list(private_qa_lines)
    # Repeat private QA 3x when mixing with ~239k public SFT so private RAG stays well represented (~10% of SFT)
    if pub_sft.exists():
        merged_lines = private_qa_lines * 3
        with pub_sft.open("r", encoding="utf-8") as f_pub:
            merged_lines.extend(ln.rstrip("\r\n") for ln in f_pub if ln.strip())
    rng.shuffle(merged_lines)
    merged_sft_path = sft_dir / "merged_train.jsonl"
    merged_sft_path.write_text("\n".join(merged_lines) + ("\n" if merged_lines else ""), encoding="utf-8")

    stats: dict[str, object] = {
        "corpus_name": corpus_name,
        "files_scanned": len(md_files),
        "docs_train": docs_kept_train,
        "docs_val": docs_kept_val,
        "docs_deduped": docs_deduped,
        "docs_empty": docs_empty,
        "raw_bytes": raw_bytes_total,
        "clean_bytes": clean_bytes_total,
        "html_reduction_pct": round(100.0 * (1.0 - clean_bytes_total / max(raw_bytes_total, 1)), 2),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "scripts": dict(script_counts.most_common()),
        "linked_anchors": linked_anchors,
        "private_qa_count": len(private_qa_lines),
        "merged_sft_count": len(merged_lines),
        "shards_dir": str(shards_dir),
        "merged_sft_jsonl": str(merged_sft_path),
    }
    (corpus_dir / "corpus_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def build_mixture_spec(private_weight: float, anchor_domains: list[str]) -> str:
    """Build a train_byte.py --mixture string combining private corpus + public anchor replay."""
    if not anchor_domains:
        return "private=1.0"
    pw = max(0.05, min(0.95, private_weight))
    rem = 1.0 - pw
    raw_anchor = {d: DEFAULT_ANCHOR_WEIGHTS.get(d, 1.0 / len(anchor_domains)) for d in anchor_domains}
    tot_a = sum(raw_anchor.values()) or 1.0
    parts = [f"private={pw:.4f}"]
    for d in sorted(anchor_domains):
        parts.append(f"{d}={rem * raw_anchor[d] / tot_a:.4f}")
    return ",".join(parts)


def build_train_corpus_command(
    corpus_name: str,
    *,
    mode: str = "adapt",
    init_from: Path | None = None,
    total_bytes: int | None = None,
    private_weight: float = 0.50,
    interleave_ratio: float = 0.30,
    run_name: str | None = None,
    model_config: Path = Path("configs/model_75m_hnet_v2_conv.yaml"),
    seed: int = 5330,
) -> list[str]:
    """Construct the exact scripts/train_byte.py command for continual private-corpus training."""
    paths = load_local_paths()
    corpus_dir = paths.data_dir / "private" / corpus_name
    manifest_path = corpus_dir / "corpus_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Prepared corpus not found: {manifest_path}. Run `research_cli.py add-corpus ... --name {corpus_name}` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    shards_dir = Path(manifest["shards_dir"])
    merged_sft = Path(manifest["merged_sft_jsonl"])
    anchors = list(manifest.get("linked_anchors", []))
    mixture = build_mixture_spec(private_weight, anchors)

    if mode == "plateau":
        default_init = paths.runs_dir / "coregrad_75m_byte_9lang_p4gb" / "ckpt_8.0GB.pt"
        ckpt = init_from or (default_init if default_init.exists() else resolve_default_checkpoint(paths.runs_dir))
        rname = run_name or f"coregrad_75m_byte_{corpus_name}_plateau"
        budget = total_bytes or 2_000_000_000
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts" / "train_byte.py"),
            "--model-config", str(model_config),
            "--run-name", rname,
            "--group", f"coregrad_75m_byte_{corpus_name}",
            "--init-from", str(ckpt),
            "--shards-dir", str(shards_dir),
            "--mixture", mixture,
            "--seq-len", "4096",
            "--micro-batch", "2",
            "--grad-accum", "64",
            "--total-bytes", str(budget),
            "--optimizer", "muon",
            "--peak-lr", "8.0e-4",
            "--min-lr", "8.0e-5",
            "--muon-lr", "0.015",
            "--weight-decay", "0.05",
            "--warmup-fraction", "0.03",
            "--decay-fraction", "0.0",
            "--target-bits-per-chunk", "5.8",
            "--compile-blocks",
            "--multilingual-probes",
            "--eval-interval", "300",
            "--seed", str(seed),
        ]
        return cmd

    # Default: fast zero-forgetting continual interleaved adaptation off flagship v1.0 at L=8,192 B
    ckpt = init_from or resolve_default_checkpoint(paths.runs_dir)
    rname = run_name or f"coregrad_75m_byte_{corpus_name}_adapt"
    budget = total_bytes or 600_000_000
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train_byte.py"),
        "--model-config", str(model_config),
        "--run-name", rname,
        "--group", f"coregrad_75m_byte_{corpus_name}",
        "--init-from", str(ckpt),
        "--shards-dir", str(shards_dir),
        "--mixture", mixture,
        "--seq-len", "8192",
        "--micro-batch", "1",
        "--grad-accum", "64",
        "--total-bytes", str(budget),
        "--optimizer", "muon",
        "--peak-lr", "2.0e-4",
        "--min-lr", "2.0e-5",
        "--muon-lr", "0.004",
        "--weight-decay", "0.05",
        "--warmup-fraction", "0.06",
        "--decay-fraction", "0.94",
        "--target-bits-per-chunk", "5.8",
        "--compile-blocks",
        "--multilingual-probes",
        "--eval-interval", "200",
        "--seed", str(seed),
    ]
    if merged_sft.exists() and interleave_ratio > 0:
        cmd.extend(["--interleave-sft-jsonl", str(merged_sft), "--interleave-ratio", f"{interleave_ratio:.2f}"])
    return cmd


@torch.no_grad()
def evaluate_adapted_corpus(
    corpus_name: str,
    adapted_checkpoint: Path,
    *,
    base_checkpoint: Path | None = None,
    seq_len: int = 8192,
    max_batches_per_domain: int = 32,
) -> dict[str, object]:
    """Compare before/after L=8,192 B BPB on held-out private val shard and public anchor domains."""
    paths = load_local_paths()
    corpus_dir = paths.data_dir / "private" / corpus_name
    shards_dir = corpus_dir / "shards"
    if not (shards_dir / "manifest.json").exists():
        raise FileNotFoundError(f"Prepared corpus shards not found under {shards_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"

    def _score(ckpt: Path) -> dict[str, float]:
        model, _tok, _ = load_checkpoint_model_and_tokenizer(ckpt, device=device)
        model.eval()
        res = evaluate_validation_bpb(
            model,
            shards_dir,
            device=device,
            seq_len=seq_len,
            batch_size=1,
            max_batches_per_domain=max_batches_per_domain,
            use_bf16=use_bf16,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {d: round(r.bpb, 4) for d, r in res.items()}

    adapted_bpb = _score(adapted_checkpoint)
    base_bpb = _score(base_checkpoint) if base_checkpoint is not None else None

    anchors = [d for d in sorted(adapted_bpb) if d != "private"]
    adapted_anchor_mean = round(sum(adapted_bpb[d] for d in anchors) / max(len(anchors), 1), 4) if anchors else None
    base_anchor_mean = (
        round(sum(base_bpb[d] for d in anchors) / max(len(anchors), 1), 4)
        if (base_bpb is not None and anchors)
        else None
    )

    return {
        "corpus_name": corpus_name,
        "seq_len": seq_len,
        "adapted_checkpoint": str(adapted_checkpoint),
        "base_checkpoint": str(base_checkpoint) if base_checkpoint else None,
        "adapted_private_bpb": adapted_bpb.get("private"),
        "base_private_bpb": base_bpb.get("private") if base_bpb else None,
        "delta_private_bpb": (
            round(adapted_bpb["private"] - base_bpb["private"], 4)
            if (base_bpb is not None and "private" in adapted_bpb and "private" in base_bpb)
            else None
        ),
        "adapted_anchor_mean_bpb": adapted_anchor_mean,
        "base_anchor_mean_bpb": base_anchor_mean,
        "delta_anchor_mean_bpb": (
            round(adapted_anchor_mean - base_anchor_mean, 4)
            if (adapted_anchor_mean is not None and base_anchor_mean is not None)
            else None
        ),
        "adapted_domains": adapted_bpb,
        "base_domains": base_bpb,
    }
