#!/usr/bin/env python3
"""Local multilingual Markdown research CLI: index any Markdown folder and chat with coregrad-Byte."""

from __future__ import annotations

import argparse
from pathlib import Path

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
    parser = argparse.ArgumentParser(description="coregrad multilingual local Markdown research CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser(
        "index",
        help="Index one or more folders of Markdown files (script-aware BM25 + EmbeddingGemma 2)",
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
    p_idx.add_argument(
        "--english-only",
        action="store_true",
        help="Skip non-English Markdown files (only needed for legacy English-only BPE checkpoints)",
    )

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
        )
        print(
            f"Indexed {stats['docs']} docs ({stats['chunks']} chunks, vectors={bool(stats['has_vectors'])}, "
            f"skipped_non_english={stats.get('skipped_non_english', 0)}) -> {out_dir}"
        )
        return 0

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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
