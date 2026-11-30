#!/usr/bin/env python3
"""Local multilingual Markdown research & continual adaptation CLI for coregrad-Byte.

Subcommands:
  index        Index one or more Markdown folders (HTML-cleaned, script-aware BM25 + EmbeddingGemma 2)
  add-corpus   Clean, deduplicate, split (95/5), and pack a private Markdown corpus for continual training
  train-corpus Run zero-forgetting interleaved continual training on a prepared private corpus
  eval-corpus  Measure before/after private validation BPB and 12-domain anchor retention
  chat         Interactive multilingual research session (supports --demo, --index, --ask)
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
from pathlib import Path

from coregrad.app.adapt import (
    build_train_corpus_command,
    evaluate_adapted_corpus,
    prepare_private_corpus,
)
from coregrad.app.cli import (
    build_markdown_index,
    ensure_multilingual_demo_index,
    has_embeddinggemma2_runtime,
    resolve_default_checkpoint,
    run_interactive_chat,
    run_single_query,
)
from coregrad.config import load_local_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="coregrad multilingual local Markdown research & adaptation CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # 1. index
    p_idx = sub.add_parser(
        "index",
        help="Index one or more folders of Markdown files (HTML-cleaned, script-aware BM25 + EmbeddingGemma 2)",
    )
    p_idx.add_argument("markdown_dirs", type=Path, nargs="+", help="One or more Markdown folders (e.g. books + notes)")
    p_idx.add_argument("--out", type=Path, default=None)
    p_idx.add_argument(
        "--use-embeddinggemma2",
        action="store_true",
        help="Encode chunks with google/embeddinggemma-2 (recommended for multilingual / non-spaced scripts)",
    )
    p_idx.add_argument("--mrl-dim", type=int, default=256)
    p_idx.add_argument("--chunk-chars", type=int, default=1000)
    p_idx.add_argument("--no-clean-html", action="store_true", help="Disable HTML styling stripper before indexing")
    p_idx.add_argument(
        "--english-only",
        action="store_true",
        help="Skip non-English Markdown files (only needed for legacy English-only BPE checkpoints)",
    )

    # 2. add-corpus (Stage 3.3 step 1)
    p_add = sub.add_parser(
        "add-corpus",
        help="Clean HTML, deduplicate, split (95/5), and pack a local Markdown corpus for continual training",
    )
    p_add.add_argument("markdown_dirs", type=Path, nargs="+", help="One or more local Markdown folders")
    p_add.add_argument("--name", type=str, required=True, help="Short local corpus name (stored under data/private/<name>)")
    p_add.add_argument("--val-fraction", type=float, default=0.05, help="Document-level held-out validation share")
    p_add.add_argument("--max-val-mb", type=int, default=16, help="Cap held-out validation shard size in MB")
    p_add.add_argument("--max-qa", type=int, default=8000, help="Max auto-generated domain RAG/citation SFT traces")
    p_add.add_argument("--no-clean-html", action="store_true", help="Keep raw HTML tags unchanged")
    p_add.add_argument("--also-index", action="store_true", help="Also build a local RAG index under data/index/<name>")
    p_add.add_argument("--use-embeddinggemma2", action="store_true", help="Use EmbeddingGemma 2 when --also-index is set")
    p_add.add_argument("--mrl-dim", type=int, default=256)
    p_add.add_argument("--seed", type=int, default=5330)

    # 3. train-corpus (Stage 3.3 step 2)
    p_tr = sub.add_parser(
        "train-corpus",
        help="Run zero-forgetting interleaved continual training on a prepared private corpus",
    )
    p_tr.add_argument("--name", type=str, required=True, help="Prepared corpus name (from add-corpus)")
    p_tr.add_argument(
        "--mode",
        choices=["adapt", "plateau"],
        default="adapt",
        help="'adapt' = fast low-LR 8KB interleaved branch off v1.0; 'plateau' = 4KB WSD continuation off ckpt_8.0GB.pt",
    )
    p_tr.add_argument("--init-from", type=Path, default=None, help="Override starting checkpoint")
    p_tr.add_argument("--total-bytes", type=int, default=None, help="Training budget in UTF-8 bytes (e.g. 600000000)")
    p_tr.add_argument("--private-weight", type=float, default=0.50, help="Sampling share for private corpus (0.05..0.95)")
    p_tr.add_argument("--interleave-ratio", type=float, default=0.30, help="SFT microbatch share in adapt mode")
    p_tr.add_argument("--run-name", type=str, default=None, help="Custom run directory name under runs/")
    p_tr.add_argument("--dry-run", action="store_true", help="Print the resolved train_byte.py command without running")
    p_tr.add_argument("--seed", type=int, default=5330)

    # 4. eval-corpus (Stage 3.3 step 3)
    p_ev = sub.add_parser(
        "eval-corpus",
        help="Evaluate before/after BPB on held-out private val shard and 12 public anchor domains",
    )
    p_ev.add_argument("--name", type=str, required=True, help="Prepared corpus name")
    p_ev.add_argument("--checkpoint", type=Path, required=True, help="Adapted checkpoint to evaluate")
    p_ev.add_argument("--base-checkpoint", type=Path, default=None, help="Optional baseline checkpoint for Δ comparison")
    p_ev.add_argument("--seq-len", type=int, default=8192)
    p_ev.add_argument("--max-batches", type=int, default=32)

    # 5. chat
    p_chat = sub.add_parser("chat", help="Start interactive multilingual research session")
    p_chat.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to checkpoint (defaults to flagship coregrad-75m-byte v1.0 if present)",
    )
    p_chat.add_argument("--index", type=Path, default=None, help="Path to built Markdown index directory")
    p_chat.add_argument(
        "--demo",
        action="store_true",
        help="Auto-build & mount the 9-language / 6-script public-domain Markdown demo library",
    )
    p_chat.add_argument("--rebuild-demo", action="store_true", help="Force rebuilding the --demo index")
    p_chat.add_argument("--tokenizer", type=Path, default=None, help="BPE tokenizer path (ignored for coregrad-Byte)")
    p_chat.add_argument(
        "--use-embeddinggemma2",
        action="store_true",
        help="Force EmbeddingGemma 2 dense retrieval (auto-detected if index contains embeddings.npy)",
    )
    p_chat.add_argument("--bm25-only", action="store_true", help="Disable EmbeddingGemma 2 and use script-aware BM25 only")
    p_chat.add_argument("--mrl-dim", type=int, default=256)
    p_chat.add_argument("--temperature", type=float, default=0.0)
    p_chat.add_argument("--ask", type=str, default=None, help="Run a single non-interactive query and exit")
    p_chat.add_argument("--show-sources", action="store_true", help="Print retrieved/cited source snippets with --ask")
    p_chat.add_argument("--no-think", action="store_true", help="Hide <|think|> reasoning panels by default")
    p_chat.add_argument("--no-trace", action="store_true", help="Hide <|call|> tool/DSL trace panels by default")
    p_chat.add_argument("--plain", action="store_true", help="Disable Rich TUI styling (plain text output)")
    p_chat.add_argument(
        "--kv-cache",
        action="store_true",
        help="Opt-in Phase 4B GQA KV-bank injection mode (legacy CoreGradLM checkpoints only)",
    )
    p_chat.add_argument(
        "--query-head",
        type=Path,
        default=None,
        help="Optional trained LatentQueryHead checkpoint for zero-token latent retrieval with --kv-cache",
    )
    p_chat.add_argument("--kv-top-k", type=int, default=4, help="Passages injected into GQA KV bank")

    args = parser.parse_args()
    paths = load_local_paths()

    if args.cmd == "index":
        out_dir = args.out or (paths.data_dir / "index" / args.markdown_dirs[0].name)
        want_dense = args.use_embeddinggemma2
        if want_dense and not has_embeddinggemma2_runtime():
            raise SystemExit(
                "EmbeddingGemma 2 requested, but 'sentence-transformers' is not installed. "
                "Run: uv sync --extra dev --extra retrieval"
            )
        stats = build_markdown_index(
            args.markdown_dirs,
            out_dir,
            use_embeddinggemma2=want_dense,
            mrl_dim=args.mrl_dim,
            chunk_chars=args.chunk_chars,
            english_only=args.english_only,
            clean_html=not args.no_clean_html,
        )
        print(
            f"Indexed {stats['docs']} docs ({stats['chunks']} chunks, vectors={bool(stats['has_vectors'])}, "
            f"skipped_non_english={stats.get('skipped_non_english', 0)}) -> {out_dir}"
        )
        return 0

    if args.cmd == "add-corpus":
        stats = prepare_private_corpus(
            args.markdown_dirs,
            args.name,
            val_fraction=args.val_fraction,
            max_val_bytes=args.max_val_mb * 1_000_000,
            max_qa=args.max_qa,
            clean_html=not args.no_clean_html,
            seed=args.seed,
        )
        print(
            f"Prepared private corpus '{args.name}':\n"
            f"  Files scanned   : {stats['files_scanned']:,} "
            f"(train={stats['docs_train']:,}, val={stats['docs_val']:,}, deduped={stats['docs_deduped']:,}, empty={stats['docs_empty']:,})\n"
            f"  Raw -> Clean    : {int(stats['raw_bytes'])/1e6:,.1f} MB -> {int(stats['clean_bytes'])/1e6:,.1f} MB "
            f"(-{stats['html_reduction_pct']}% HTML/whitespace stripped)\n"
            f"  Packed shards   : train={int(stats['train_tokens'])/1e6:,.1f} MB | val={int(stats['val_tokens'])/1e6:,.2f} MB\n"
            f"  Scripts         : {stats['scripts']}\n"
            f"  Linked anchors  : {len(stats['linked_anchors'])} public domains\n"
            f"  Domain RAG SFT  : {stats['private_qa_count']:,} generated -> {stats['merged_sft_count']:,} merged rows\n"
            f"  Output dir      : {Path(str(stats['shards_dir'])).parent}"
        )
        if args.also_index:
            idx_out = paths.data_dir / "index" / args.name
            want_dense = args.use_embeddinggemma2 and has_embeddinggemma2_runtime()
            istats = build_markdown_index(
                args.markdown_dirs,
                idx_out,
                use_embeddinggemma2=want_dense,
                mrl_dim=args.mrl_dim,
                clean_html=not args.no_clean_html,
            )
            print(f"  RAG index       : {istats['docs']} docs ({istats['chunks']} chunks, vectors={bool(istats['has_vectors'])}) -> {idx_out}")
        return 0

    if args.cmd == "train-corpus":
        cmd = build_train_corpus_command(
            args.name,
            mode=args.mode,
            init_from=args.init_from,
            total_bytes=args.total_bytes,
            private_weight=args.private_weight,
            interleave_ratio=args.interleave_ratio,
            run_name=args.run_name,
            seed=args.seed,
        )
        print("Resolved command:\n  TRITON_DEFAULT_FP_FUSION=1 " + " ".join(shlex.quote(c) for c in cmd), flush=True)
        if args.dry_run:
            return 0
        env = dict(os.environ)
        env.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
        return subprocess.call(cmd, env=env)

    if args.cmd == "eval-corpus":
        base_ckpt = args.base_checkpoint
        if base_ckpt is None:
            try:
                base_ckpt = resolve_default_checkpoint(paths.runs_dir)
            except FileNotFoundError:
                base_ckpt = None
        report = evaluate_adapted_corpus(
            args.name,
            args.checkpoint,
            base_checkpoint=base_ckpt,
            seq_len=args.seq_len,
            max_batches_per_domain=args.max_batches,
        )
        print(f"=== Corpus Evaluation: {args.name} (L={args.seq_len} B) ===")
        print(
            f"  Private val BPB : {report['adapted_private_bpb']} "
            f"(base={report['base_private_bpb']}, delta={report['delta_private_bpb']})"
        )
        print(
            f"  Anchor mean BPB : {report['adapted_anchor_mean_bpb']} "
            f"(base={report['base_anchor_mean_bpb']}, delta={report['delta_anchor_mean_bpb']})"
        )
        return 0

    # chat
    ckpt_path = args.checkpoint or resolve_default_checkpoint(paths.runs_dir)
    tok_path = args.tokenizer or (paths.data_dir / "tokenizer" / "tokenizer.json")
    index_dir = args.index
    demo_dir: Path | None = None

    if args.demo:
        demo_dir, index_dir = ensure_multilingual_demo_index(
            use_embeddinggemma2=not args.bm25_only,
            mrl_dim=args.mrl_dim,
            rebuild=args.rebuild_demo,
        )

    dense_flag: bool | None
    if args.bm25_only:
        dense_flag = False
    elif args.use_embeddinggemma2:
        dense_flag = True
    else:
        dense_flag = None  # Auto-detect from index embeddings.npy

    if args.ask is not None:
        run_single_query(
            ckpt_path,
            tok_path,
            args.ask,
            index_dir=index_dir,
            use_embeddinggemma2=dense_flag,
            mrl_dim=args.mrl_dim,
            temperature=args.temperature,
            use_kv_cache=args.kv_cache,
            query_head_path=args.query_head,
            kv_top_k=args.kv_top_k,
            show_sources=args.show_sources,
            show_think=not args.no_think,
            show_trace=not args.no_trace,
            plain=args.plain,
        )
        return 0

    run_interactive_chat(
        ckpt_path,
        tok_path,
        index_dir=index_dir,
        use_embeddinggemma2=dense_flag,
        mrl_dim=args.mrl_dim,
        temperature=args.temperature,
        use_kv_cache=args.kv_cache,
        query_head_path=args.query_head,
        kv_top_k=args.kv_top_k,
        demo_dir=demo_dir,
        show_think=not args.no_think,
        show_trace=not args.no_trace,
        plain=args.plain,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
