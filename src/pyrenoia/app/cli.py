"""Interactive multilingual local Markdown research CLI powered by pyrenoia-Byte + Hybrid EmbeddingGemma 2/BM25."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch

from pyrenoia.app.demo import MULTILINGUAL_DEMO_QUESTIONS, build_multilingual_demo_library
from pyrenoia.app.tui import ResearchTUI
from pyrenoia.config import load_local_paths
from pyrenoia.model import PyrenoiaByteLM, PyrenoiaLM, load_checkpoint_model_and_tokenizer
from pyrenoia.model.memory_bridge import (
    LatentQueryHead,
    MemoryBridgeConfig,
    PyrenoiaMemoryBridge,
    encode_kv_passage,
    forward_with_kv_bank,
)
from pyrenoia.tokenizer import ByteTokenizer, PyrenoiaTokenizer
from pyrenoia.tools import EmbeddingGemma2Embedder, HybridMarkdownIndex, SearchHit, ToolExecutor
from pyrenoia.tools.dsl import safe_dsl
from pyrenoia.tools.rollout import RolloutTrace, run_agent_rollout

_DEFAULT_CHECKPOINT_CANDIDATES: tuple[str, ...] = (
    "pyrenoia_75m_byte_v1_polish/latest.pt",
    "pyrenoia_75m_byte_9lang_stage2_polish/latest.pt",
    "coregrad_75m_byte_9lang_stage2_polish/latest.pt",
    "pyrenoia_75m_byte_9lang_stage2_interleaved/latest.pt",
    "coregrad_75m_byte_9lang_stage2_interleaved/latest.pt",
    "coregrad_32m_gru_3.5b_polish/latest.pt",
    "coregrad_125m_grpo_v2/latest.pt",
)


def has_embeddinggemma2_runtime() -> bool:
    """Return True if sentence_transformers is installed for EmbeddingGemma 2."""
    return importlib.util.find_spec("sentence_transformers") is not None


def resolve_default_checkpoint(runs_dir: Path | None = None) -> Path:
    """Locate the highest-priority local coregrad checkpoint automatically."""
    root = runs_dir or load_local_paths().runs_dir
    for rel in _DEFAULT_CHECKPOINT_CANDIDATES:
        cand = root / rel
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"No default checkpoint found under {root}. Pass --checkpoint <path> or train/download coregrad-75m-byte v1.0."
    )


def _open_hybrid_index(
    index_dir: Path | None,
    *,
    use_embeddinggemma2: bool | None = None,
    mrl_dim: int = 256,
) -> HybridMarkdownIndex | None:
    """Open an existing HybridMarkdownIndex, auto-attaching EmbeddingGemma 2 when vectors are present."""
    if index_dir is None or not index_dir.exists():
        return None
    probe = HybridMarkdownIndex(index_dir, embedder=None)
    meta = probe.load_meta()
    idx_has_vecs = probe.has_vectors
    idx_dim = probe.vector_dim or (int(meta["mrl_dim"]) if isinstance(meta.get("mrl_dim"), int) else mrl_dim)
    probe.close()

    want_dense = idx_has_vecs if use_embeddinggemma2 is None else (use_embeddinggemma2 and idx_has_vecs)
    embedder: EmbeddingGemma2Embedder | None = None
    if want_dense:
        if has_embeddinggemma2_runtime():
            embedder = EmbeddingGemma2Embedder(mrl_dim=idx_dim)
        else:
            print(
                "[note] Index contains dense vectors, but 'sentence-transformers' is not installed "
                "(run `uv sync --extra dev --extra retrieval`). Falling back to script-aware BM25."
            )
    return HybridMarkdownIndex(index_dir, embedder=embedder)


def ensure_multilingual_demo_index(
    *,
    use_embeddinggemma2: bool = True,
    mrl_dim: int = 256,
    rebuild: bool = False,
) -> tuple[Path, Path]:
    """Build and index the 9-language / 6-script public-domain demo library if needed."""
    paths = load_local_paths()
    demo_dir = paths.data_dir / "demo_multilingual"
    index_dir = paths.data_dir / "index" / "demo_multilingual"
    if rebuild or not demo_dir.exists() or not any(demo_dir.glob("*.md")):
        build_multilingual_demo_library(demo_dir)

    want_dense = use_embeddinggemma2 and has_embeddinggemma2_runtime()
    need_index = rebuild or not (index_dir / "index.sqlite").exists()
    if not need_index and want_dense and not (index_dir / "embeddings.npy").exists():
        need_index = True
    if need_index:
        print(
            f"[demo] Indexing 9-language public demo library -> {index_dir} "
            f"(EmbeddingGemma 2={'ON' if want_dense else 'OFF'}) ...",
            flush=True,
        )
        stats = build_markdown_index(
            demo_dir,
            index_dir,
            use_embeddinggemma2=want_dense,
            mrl_dim=mrl_dim,
            chunk_chars=1000,
            english_only=False,
        )
        print(
            f"[demo] Ready: {stats['docs']} docs, {stats['chunks']} chunks, vectors={bool(stats['has_vectors'])}.",
            flush=True,
        )
    return demo_dir, index_dir


class _LatentKVSession:
    """Opt-in Phase 4B runtime: optional LatentQueryHead retrieval + cached GQA KV-bank injection (PyrenoiaLM)."""

    def __init__(
        self,
        model: PyrenoiaLM,
        tokenizer: PyrenoiaTokenizer,
        index: HybridMarkdownIndex,
        device: torch.device,
        *,
        query_head_path: Path | None = None,
        top_k: int = 4,
        max_passage_tokens: int = 220,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.index = index
        self.device = device
        self.top_k = top_k
        self.max_passage_tokens = max_passage_tokens
        self._kv_memo: dict[tuple[str, int], list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self._query_head: LatentQueryHead | None = None
        self._query_layer: int = model.cfg.n_layer
        self._bridge: PyrenoiaMemoryBridge | None = None

        if query_head_path is not None:
            qh_ckpt = torch.load(query_head_path, map_location="cpu", weights_only=False)
            self._query_layer = int(qh_ckpt["layer"])
            self._query_head = LatentQueryHead(
                d_model=int(qh_ckpt["d_model"]),
                query_dim=int(qh_ckpt["query_dim"]),
            ).to(device).eval()
            self._query_head.load_state_dict(qh_ckpt["state_dict"])
            self._bridge = PyrenoiaMemoryBridge(
                model, MemoryBridgeConfig(bridge_layers=(), freeze_base=True), memory_mode="retro"
            ).to(device).eval()

    @torch.no_grad()
    def _retrieve(self, question: str) -> tuple[list[SearchHit], str]:
        if self._query_head is not None and self._bridge is not None:
            ids = self.tokenizer.encode(question, add_bos=True, add_eos=False)[:128]
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            amp = self.device.type == "cuda"
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp):
                h = self._bridge.extract_layer_hidden(x, (self._query_layer,))[self._query_layer][:, -1, :]
                q_vec = self._query_head(h.float()).squeeze(0).cpu().numpy()
            try:
                hits = self.index.search_by_vector(q_vec, k=self.top_k)
                if hits:
                    return hits, f"latent_query(layer={self._query_layer})"
            except ValueError:
                pass
        return self.index.search(question, k=self.top_k), "hybrid_search"

    @torch.no_grad()
    def _get_kv(self, hit: SearchHit) -> list[tuple[torch.Tensor, torch.Tensor]]:
        key = (hit.doc_id, hit.start)
        if key not in self._kv_memo:
            ids = self.tokenizer.encode(
                f"Passage [{hit.doc_id} | {hit.title}]: {hit.text}\n\n",
                add_bos=True,
                add_eos=False,
            )[: self.max_passage_tokens]
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            amp = self.device.type == "cuda"
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp):
                kv = encode_kv_passage(self.model, x)
            self._kv_memo[key] = [(k.to(torch.bfloat16).cpu(), v.to(torch.bfloat16).cpu()) for k, v in kv]
        return self._kv_memo[key]

    @torch.no_grad()
    def answer(self, question: str, max_new_tokens: int = 96) -> tuple[str, list[str], str]:
        hits, mode = self._retrieve(question)
        kv_bank: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        if hits:
            kvs = [self._get_kv(h) for h in hits]
            max_mem = self.model.cfg.max_seq_len - 192
            n_layer = len(kvs[0])
            kv_bank = []
            for li in range(n_layer):
                ks = torch.cat(
                    [kv[li][0] if i == 0 else kv[li][0][:, :, 1:, :] for i, kv in enumerate(kvs)], dim=2
                )[:, :, :max_mem, :].to(self.device)
                vs = torch.cat(
                    [kv[li][1] if i == 0 else kv[li][1][:, :, 1:, :] for i, kv in enumerate(kvs)], dim=2
                )[:, :, :max_mem, :].to(self.device)
                kv_bank.append((ks, vs))

        p_ids = self.tokenizer.encode(
            f"\n\nQuestion: {question}\nAnswer:", add_bos=(kv_bank is None), add_eos=False
        )
        x = torch.tensor([p_ids], dtype=torch.long, device=self.device)
        eos_id = self.tokenizer.eos_id
        amp = self.device.type == "cuda"
        gen: list[int] = []
        for _ in range(max_new_tokens):
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=amp):
                logits, _ = forward_with_kv_bank(self.model, x, kv_bank=kv_bank)
            nxt = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            if nxt == eos_id:
                break
            gen.append(nxt)
            x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=self.device)], dim=1)
        ans = self.tokenizer.decode(gen, skip_special_tokens=True).strip()
        return ans, sorted({h.doc_id for h in hits}), mode


def build_markdown_index(
    markdown_dirs: Path | list[Path],
    index_dir: Path,
    *,
    use_embeddinggemma2: bool = False,
    mrl_dim: int = 256,
    chunk_chars: int = 1000,
    english_only: bool = False,
    clean_html: bool = True,
) -> dict[str, int]:
    embedder = EmbeddingGemma2Embedder(mrl_dim=mrl_dim, compile_model=True) if use_embeddinggemma2 else None
    index = HybridMarkdownIndex(index_dir, embedder=embedder)
    try:
        stats = index.index_markdown_directory(
            markdown_dirs, chunk_chars=chunk_chars, english_only=english_only, clean_html=clean_html
        )
    finally:
        index.close()
    return stats


def _collect_sources(index: HybridMarkdownIndex | None, doc_ids: list[str] | set[str]) -> list[dict[str, object]]:
    if index is None:
        return []
    out: list[dict[str, object]] = []
    for did in sorted(set(doc_ids)):
        doc = index.read(did, start=0, length=500)
        if "error" in doc:
            out.append({"doc_id": did, "error": doc["error"]})
        else:
            out.append(doc)
    return out


def _load_model_universal(
    checkpoint_path: Path,
    tokenizer_path: Path | None,
    device: torch.device,
) -> tuple[PyrenoiaLM | PyrenoiaByteLM, PyrenoiaTokenizer | ByteTokenizer]:
    model, tokenizer, _ = load_checkpoint_model_and_tokenizer(
        checkpoint_path,
        device=device,
        tokenizer_path=tokenizer_path,
    )
    model.eval()
    return model, tokenizer


def run_single_query(
    checkpoint_path: Path,
    tokenizer_path: Path | None,
    question: str,
    index_dir: Path | None = None,
    *,
    use_embeddinggemma2: bool | None = None,
    mrl_dim: int = 256,
    temperature: float = 0.0,
    use_kv_cache: bool = False,
    query_head_path: Path | None = None,
    kv_top_k: int = 4,
    show_sources: bool = False,
    show_think: bool = True,
    show_trace: bool = True,
    plain: bool = False,
) -> RolloutTrace | None:
    tui = ResearchTUI(plain=plain)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = _load_model_universal(checkpoint_path, tokenizer_path, device)
    index = _open_hybrid_index(index_dir, use_embeddinggemma2=use_embeddinggemma2, mrl_dim=mrl_dim)

    try:
        if use_kv_cache and index is not None:
            if isinstance(model, PyrenoiaByteLM) or isinstance(tokenizer, ByteTokenizer):
                tui.print_info("[note] --kv-cache is only supported on dense PyrenoiaLM checkpoints; using 4-tool hybrid mode.")
            else:
                session = _LatentKVSession(
                    model, tokenizer, index, device, query_head_path=query_head_path, top_k=kv_top_k
                )
                answer, docs, mode = session.answer(question)
                print(f"Question : {question}")
                print(f"Mode     : kv-cache ({mode}, k={kv_top_k})")
                print(f"Answer   : {answer}")
                if docs:
                    print(f"KV Docs  : {', '.join(docs)}")
                return None

        max_new = 220 if isinstance(model, PyrenoiaByteLM) else 160
        trace = run_agent_rollout(
            model,
            tokenizer,
            question,
            ToolExecutor(index),
            device,
            max_tool_turns=4,
            max_new_tokens_per_turn=max_new,
            temperature=temperature,
        )
        tui.render_trace(trace, show_think=show_think, show_trace=show_trace, show_question=True)
        if show_sources and index is not None:
            tui.print_sources(_collect_sources(index, trace.cited_doc_ids or trace.retrieved_doc_ids))
        return trace
    finally:
        if index is not None:
            index.close()


def _load_examples(demo_dir: Path | None = None) -> list[dict[str, str]]:
    questions: list[dict[str, str]] = list(MULTILINGUAL_DEMO_QUESTIONS)
    if demo_dir is not None and (demo_dir / "_demo_questions.json").exists():
        try:
            loaded = json.loads((demo_dir / "_demo_questions.json").read_text(encoding="utf-8"))
            if isinstance(loaded, list) and loaded:
                questions = loaded
        except (OSError, json.JSONDecodeError):
            pass
    return questions


def run_interactive_chat(
    checkpoint_path: Path,
    tokenizer_path: Path | None,
    index_dir: Path | None = None,
    *,
    use_embeddinggemma2: bool | None = None,
    mrl_dim: int = 256,
    temperature: float = 0.0,
    use_kv_cache: bool = False,
    query_head_path: Path | None = None,
    kv_top_k: int = 4,
    demo_dir: Path | None = None,
    show_think: bool = True,
    show_trace: bool = True,
    plain: bool = False,
) -> None:
    tui = ResearchTUI(plain=plain)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = _load_model_universal(checkpoint_path, tokenizer_path, device)
    index = _open_hybrid_index(index_dir, use_embeddinggemma2=use_embeddinggemma2, mrl_dim=mrl_dim)

    executor = ToolExecutor(index)
    kv_session: _LatentKVSession | None = None
    if use_kv_cache and index is not None:
        if isinstance(model, PyrenoiaByteLM) or isinstance(tokenizer, ByteTokenizer):
            tui.print_info("[note] --kv-cache is only supported on dense PyrenoiaLM checkpoints; using 4-tool hybrid mode.")
        else:
            kv_session = _LatentKVSession(
                model, tokenizer, index, device, query_head_path=query_head_path, top_k=kv_top_k
            )

    is_byte = isinstance(model, PyrenoiaByteLM)
    ret_tag = "none (pure cognitive core + pyrenoia-DSL)"
    if index is not None:
        vec_tag = (
            f"EmbeddingGemma2({index.vector_dim}d) + Script-BM25"
            if (index.embedder is not None and index.has_vectors)
            else "Script-BM25"
        )
        n_docs = len(index.list_docs(limit=100_000))
        ret_tag = f"{vec_tag} ({n_docs:,} docs)"
    mode_tag = f"kv-cache(k={kv_top_k})" if kv_session is not None else "4-tool + pyrenoia-DSL"
    tui.print_banner(
        model_name=model.cfg.name,
        params_m=model.num_parameters() / 1e6,
        is_byte=is_byte,
        device=str(device),
        mode_tag=mode_tag,
        index_tag=ret_tag,
    )
    if demo_dir is not None:
        tui.print_examples(_load_examples(demo_dir))

    last_trace: RolloutTrace | None = None
    max_new = 220 if is_byte else 160

    try:
        while True:
            try:
                question = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not question:
                continue
            low = question.lower()
            if low in {"exit", "quit", ":q", "/quit", "/exit"}:
                break
            if low == "/help":
                tui.print_help()
                continue
            if low == "/think":
                show_think = not show_think
                tui.print_info(f"[think] {'ON' if show_think else 'OFF'}", style="cyan")
                continue
            if low == "/trace":
                show_trace = not show_trace
                tui.print_info(f"[trace] {'ON' if show_trace else 'OFF'}", style="yellow")
                continue
            if low == "/examples":
                tui.print_examples(_load_examples(demo_dir))
                continue
            if low == "/sources":
                if last_trace is None:
                    tui.print_info("[sources] Ask a question first.")
                else:
                    tui.print_sources(_collect_sources(index, last_trace.cited_doc_ids or last_trace.retrieved_doc_ids))
                continue
            if low.startswith("/docs"):
                if index is None:
                    tui.print_info("[docs] No index mounted.")
                else:
                    flt = question[5:].strip()
                    tui.print_docs(index.list_docs(filter_text=flt, limit=30))
                continue
            if low.startswith("/search "):
                if index is None:
                    tui.print_info("[search] No index mounted.")
                else:
                    q = question[8:].strip()
                    tui.print_search_hits(index.search(q, k=5))
                continue
            if low.startswith("/calc "):
                expr = question[6:].strip()
                try:
                    tui.print_info(f"[pyrenoia-DSL] {expr}  =>  {safe_dsl(expr)}", style="bold green")
                except Exception as exc:  # noqa: BLE001
                    tui.print_info(f"[pyrenoia-DSL error] {exc}", style="bold red")
                continue

            if kv_session is not None:
                answer, docs, mode = kv_session.answer(question)
                tui.print_info(f"[kv-cache:{mode}] docs={docs}")
                print(f"coregrad> {answer}")
                continue

            trace = run_agent_rollout(
                model,
                tokenizer,
                question,
                executor,
                device,
                max_tool_turns=4,
                max_new_tokens_per_turn=max_new,
                temperature=temperature,
            )
            last_trace = trace
            tui.render_trace(trace, show_think=show_think, show_trace=show_trace, show_question=False)
    finally:
        if index is not None:
            index.close()
