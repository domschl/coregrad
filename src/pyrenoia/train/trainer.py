"""Core pretraining loop for coregrad with WSD schedule, checkpointing, and live monitor logging."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pyrenoia.config import REPO_ROOT, load_local_paths, load_yaml
from pyrenoia.data import MixtureDataLoader
from pyrenoia.eval import (
    evaluate_completion_probes,
    evaluate_grammar_pairs,
    evaluate_validation_bpb,
    run_qualitative_suite,
    summarize_bpb,
)
from pyrenoia.model import ModelConfig, PyrenoiaLM
from pyrenoia.tokenizer import PyrenoiaTokenizer
from pyrenoia.train.monitor import RunLogger
from pyrenoia.train.optim import build_optimizer
from pyrenoia.train.schedule import wsd_lr
from pyrenoia.train.sft import load_encoded_sft_examples, pack_examples_to_rows, pack_sft_batch


@dataclass
class TrainConfig:
    run_name: str = "coregrad_12m_smoke"
    model_config: str = "configs/model_12m.yaml"
    optimizer: str = "adamw"
    total_tokens: int = 150_000_000
    seq_len: int = 1024
    micro_batch: int = 16
    grad_accum: int = 4
    peak_lr: float = 1.0e-3
    min_lr: float = 1.0e-4
    muon_lr: float = 0.02
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    warmup_fraction: float = 0.03
    decay_fraction: float = 0.15
    decay_style: str = "cosine"
    compile_model: bool = True
    activation_checkpointing: bool = False
    seed: int = 1337
    log_interval: int = 10
    eval_interval: int = 200
    eval_val_batches: int = 16
    sample_count: int = 6
    sample_max_tokens: int = 96
    save_interval: int = 500
    init_optimizer: bool = False
    interleave_sft_jsonl: str | None = None
    interleave_sft_ratio: float = 0.0
    latent_align_dir: str | None = None
    latent_align_weight: float = 0.0
    latent_align_batch: int = 16
    latent_align_every: int = 2
    mixture: dict[str, float] = field(
        default_factory=lambda: {
            "edu-en": 0.45,
            "cosmo": 0.25,
            "code-starcoder": 0.17,
            "finemath": 0.13,
        }
    )

    @property
    def tokens_per_step(self) -> int:
        return self.seq_len * self.micro_batch * self.grad_accum

    @property
    def total_steps(self) -> int:
        return max(1, self.total_tokens // self.tokens_per_step)

    @classmethod
    def from_yaml(cls, path: Path | str, **overrides: Any) -> TrainConfig:
        data = load_yaml(Path(path))
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)


def _save_checkpoint(
    path: Path,
    *,
    model: PyrenoiaLM,
    optimizer: Any,
    step: int,
    tokens_seen: int,
    best_bpb: float,
    train_cfg: TrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "step": step,
            "tokens_seen": tokens_seen,
            "best_bpb": best_bpb,
            "model_config": asdict(model.cfg),
            "train_config": asdict(train_cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        tmp_path,
    )
    tmp_path.replace(path)


class _PackedSFTCycle:
    """Cyclic packed assistant-masked SFT batch sampler for interleaved WSD mid-training.

    Supports either a `.jsonl` trajectory file (tokenized/packed on load) or a pre-packed
    memory-mapped directory containing `ids.bin`, `mask.bin`, and `meta.json`.
    """

    def __init__(
        self,
        jsonl_path: Path,
        tokenizer: PyrenoiaTokenizer,
        seq_len: int,
        batch_size: int,
        seed: int = 1337,
    ) -> None:
        self.seq_len = seq_len
        self.pad_id = tokenizer.pad_id
        self.batch_size = batch_size
        self.rng = random.Random(seed)
        self.rows: list[tuple[list[int], list[int]]] | None = None
        self._ids_mm: np.memmap | None = None
        self._mask_mm: np.memmap | None = None

        if jsonl_path.is_dir():
            meta = json.loads((jsonl_path / "meta.json").read_text(encoding="utf-8"))
            if int(meta["seq_len"]) != seq_len:
                raise ValueError(
                    f"Packed SFT memmap seq_len mismatch: {meta['seq_len']} != {seq_len}"
                )
            if int(meta["vocab_size"]) != tokenizer.vocab_size:
                raise ValueError(
                    f"Packed SFT memmap vocab_size mismatch: {meta['vocab_size']} != {tokenizer.vocab_size}"
                )
            self.num_rows = int(meta["num_rows"])
            self.n_examples = int(meta.get("n_examples", self.num_rows))
            row_width = seq_len + 1
            self._ids_mm = np.memmap(
                jsonl_path / "ids.bin", dtype=np.uint16, mode="r", shape=(self.num_rows, row_width)
            )
            self._mask_mm = np.memmap(
                jsonl_path / "mask.bin", dtype=np.uint8, mode="r", shape=(self.num_rows, row_width)
            )
        else:
            examples = load_encoded_sft_examples(jsonl_path, tokenizer, max_seq_len=seq_len)
            if not examples:
                raise ValueError(f"No valid SFT examples loaded from {jsonl_path}")
            self.rows = pack_examples_to_rows(
                examples, seq_len=seq_len, pad_id=self.pad_id, seed=seed
            )
            self.num_rows = len(self.rows)
            self.n_examples = len(examples)

        self.order = list(range(self.num_rows))
        self.rng.shuffle(self.order)
        self.cursor = 0

    def next_batch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        idxs: list[int] = []
        while len(idxs) < self.batch_size:
            if self.cursor >= len(self.order):
                self.rng.shuffle(self.order)
                self.cursor = 0
            idxs.append(self.order[self.cursor])
            self.cursor += 1

        if self._ids_mm is not None and self._mask_mm is not None:
            ids = np.asarray(self._ids_mm[idxs], dtype=np.int64)
            mask = np.asarray(self._mask_mm[idxs], dtype=np.bool_)
            x = torch.from_numpy(ids[:, :-1])
            y_ids = torch.from_numpy(ids[:, 1:])
            y_mask = torch.from_numpy(mask[:, 1:])
            y = torch.where(y_mask, y_ids, torch.full_like(y_ids, -100))
        else:
            assert self.rows is not None
            batch = [self.rows[i] for i in idxs]
            x, y = pack_sft_batch(batch, seq_len=self.seq_len, pad_id=self.pad_id)
        return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


class _LatentAnchorBank:
    """Memory-mapped precomputed semantic teacher embeddings for prelude/loop latent alignment."""

    def __init__(self, anchor_dir: Path, *, seed: int = 1337) -> None:
        self.train_ids = np.load(anchor_dir / "train_ids.npy", mmap_mode="r")
        self.train_lens = np.load(anchor_dir / "train_lens.npy", mmap_mode="r")
        self.train_embs = np.load(anchor_dir / "train_embs.npy", mmap_mode="r")
        self.val_ids = np.load(anchor_dir / "val_ids.npy", mmap_mode="r")
        self.val_lens = np.load(anchor_dir / "val_lens.npy", mmap_mode="r")
        self.val_embs = np.load(anchor_dir / "val_embs.npy", mmap_mode="r")
        self.n_train = len(self.train_ids)
        self.n_val = len(self.val_ids)
        self.rng = np.random.default_rng(seed)

    def sample_train(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idxs = self.rng.integers(0, self.n_train, size=batch_size)
        ids = torch.from_numpy(np.array(self.train_ids[idxs], dtype=np.int64))
        lens = torch.from_numpy(np.array(self.train_lens[idxs], dtype=np.int64))
        embs = torch.from_numpy(np.array(self.train_embs[idxs], dtype=np.float32))
        return (
            ids.to(device, non_blocking=True),
            lens.to(device, non_blocking=True),
            embs.to(device, non_blocking=True),
        )

    def iter_val(
        self, batch_size: int, max_items: int, device: torch.device
    ) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        limit = min(self.n_val, max_items)
        out: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for s in range(0, limit, batch_size):
            e = min(limit, s + batch_size)
            ids = torch.from_numpy(np.array(self.val_ids[s:e], dtype=np.int64)).to(device)
            lens = torch.from_numpy(np.array(self.val_lens[s:e], dtype=np.int64)).to(device)
            embs = torch.from_numpy(np.array(self.val_embs[s:e], dtype=np.float32)).to(device)
            out.append((ids, lens, embs))
        return out


def train_pretrain(
    cfg: TrainConfig,
    *,
    resume: bool = False,
    init_from: Path | None = None,
    init_optimizer: bool | None = None,
    shards_dir: Path | None = None,
    tokenizer_path: Path | None = None,
    runs_dir: Path | None = None,
    device: torch.device | None = None,
) -> Path:
    """Run WSD pretraining with live monitor logging, periodic evals, and sample generations."""
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    paths = load_local_paths()
    shards_root = shards_dir or (paths.data_dir / "shards")
    tok_path = tokenizer_path or (paths.data_dir / "tokenizer" / "tokenizer.json")
    run_root = (runs_dir or paths.runs_dir) / cfg.run_name
    run_root.mkdir(parents=True, exist_ok=True)

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(cfg.seed)
    tokenizer = PyrenoiaTokenizer.from_file(tok_path)

    model_cfg_path = Path(cfg.model_config)
    if not model_cfg_path.is_absolute():
        model_cfg_path = REPO_ROOT / model_cfg_path
    model_cfg = ModelConfig.from_yaml(
        model_cfg_path,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=max(cfg.seq_len, 2048),
        activation_checkpointing=cfg.activation_checkpointing,
    )
    model = PyrenoiaLM(model_cfg).to(dev)
    optimizer = build_optimizer(
        model,
        optimizer_type=cfg.optimizer,
        lr=cfg.peak_lr,
        muon_lr=cfg.muon_lr,
        weight_decay=cfg.weight_decay,
    )

    start_step = 0
    tokens_seen = 0
    best_bpb = float("inf")

    latest_ckpt = run_root / "latest.pt"
    if resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        best_bpb = float(ckpt.get("best_bpb", float("inf")))
        print(f"[resume] Loaded {latest_ckpt} at step={start_step:,} ({tokens_seen/1e6:.2f}M tok)", flush=True)
    elif init_from is not None:
        ckpt = torch.load(init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        load_opt = cfg.init_optimizer if init_optimizer is None else init_optimizer
        if load_opt and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            print(f"[init-from] Loaded weights + optimizer state from {init_from}", flush=True)
        else:
            print(f"[init-from] Loaded weights from {init_from}", flush=True)

    train_model: torch.nn.Module = (
        torch.compile(model) if (cfg.compile_model and dev.type == "cuda") else model
    )

    total_steps = cfg.total_steps
    warmup_steps = int(total_steps * cfg.warmup_fraction)
    decay_steps = int(total_steps * cfg.decay_fraction)

    logger = RunLogger(
        run_root,
        meta={
            "name": cfg.run_name,
            "model": model_cfg.name,
            "params": model.num_parameters(),
            "non_emb_params": model.num_parameters(non_embedding=True),
            "optimizer": cfg.optimizer,
            "total_tokens": cfg.total_tokens,
            "total_steps": total_steps,
            "tokens_per_step": cfg.tokens_per_step,
            "seq_len": cfg.seq_len,
            "peak_lr": cfg.peak_lr,
            "mixture": cfg.mixture,
        },
    )

    # Shift loader seed on resume so resumed runs see fresh batches
    loader = MixtureDataLoader(
        shards_root,
        weights=cfg.mixture,
        seq_len=cfg.seq_len,
        batch_size=cfg.micro_batch,
        seed=cfg.seed + start_step,
        split="train",
    )

    sft_cycle: _PackedSFTCycle | None = None
    n_sft_micro = 0
    if cfg.interleave_sft_jsonl and cfg.interleave_sft_ratio > 0.0:
        sft_path = Path(cfg.interleave_sft_jsonl)
        if not sft_path.is_absolute():
            sft_path = REPO_ROOT / sft_path
        sft_cycle = _PackedSFTCycle(
            sft_path,
            tokenizer=tokenizer,
            seq_len=cfg.seq_len,
            batch_size=cfg.micro_batch,
            seed=cfg.seed + start_step + 777,
        )
        n_sft_micro = max(1, min(cfg.grad_accum, round(cfg.grad_accum * cfg.interleave_sft_ratio)))
        print(
            f"[interleave] Loaded {sft_cycle.n_examples:,} SFT trajectories -> {sft_cycle.num_rows:,} packed rows | "
            f"ratio={n_sft_micro}/{cfg.grad_accum} ({100.0 * n_sft_micro / cfg.grad_accum:.1f}% masked SFT)",
            flush=True,
        )

    anchor_bank: _LatentAnchorBank | None = None
    if cfg.latent_align_dir and cfg.latent_align_weight > 0.0:
        if model_cfg.latent_align_dim <= 0:
            raise ValueError("latent_align_dir requires model_cfg.latent_align_dim > 0")
        align_path = Path(cfg.latent_align_dir)
        if not align_path.is_absolute():
            align_path = REPO_ROOT / align_path
        anchor_bank = _LatentAnchorBank(align_path, seed=cfg.seed + start_step + 999)
        print(
            f"[latent-align] Loaded {anchor_bank.n_train:,} train / {anchor_bank.n_val:,} val anchors "
            f"(w={cfg.latent_align_weight}, bsz={cfg.latent_align_batch}, every={cfg.latent_align_every} steps)",
            flush=True,
        )

    print(
        f"Starting {cfg.run_name} | {model_cfg.name} ({model.num_parameters()/1e6:.2f}M params) | "
        f"opt={cfg.optimizer} | steps={start_step:,}..{total_steps:,} "
        f"({cfg.tokens_per_step:,} tok/step -> {cfg.total_tokens/1e6:,.1f}M tok) | device={dev}",
        flush=True,
    )

    amp_enabled = dev.type == "cuda"
    t_run_start = time.perf_counter()

    def _mean_rep4(sample_list: list[dict[str, str]]) -> float:
        rates: list[float] = []
        for s in sample_list:
            words = s.get("completion", "").lower().split()
            if len(words) < 6:
                rates.append(0.0)
                continue
            grams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
            rates.append(1.0 - len(set(grams)) / len(grams))
        return round(sum(rates) / max(len(rates), 1), 4)

    def _step_vitals() -> tuple[float, float]:
        max_lgn = 0.0
        max_w = 0.0
        for name, p in model.named_parameters():
            if p.grad is not None:
                gn = float(p.grad.detach().float().norm().item())
                max_lgn = max(max_lgn, gn)
            if p.ndim >= 2 and "tok_emb" not in name and "lm_head" not in name:
                wrms = float(p.detach().float().pow(2).mean().sqrt().item())
                max_w = max(max_w, wrms)
        return max_lgn, max_w

    def run_eval_and_samples(cur_step: int, cur_tokens: int) -> float:
        model.eval()
        val_bsz = max(1, min(cfg.micro_batch, 8))
        # Keep total evaluated validation tokens consistent across micro_batch=4 vs 8
        val_batches = cfg.eval_val_batches * max(1, 8 // val_bsz)
        bpb_res = evaluate_validation_bpb(
            model,
            shards_root,
            device=dev,
            seq_len=min(cfg.seq_len, 1024),
            batch_size=val_bsz,
            max_batches_per_domain=val_batches,
            use_bf16=amp_enabled,
        )
        summary = summarize_bpb(bpb_res)
        mean_bpb = float(summary["mean_bpb"])  # type: ignore[arg-type]
        dom_bpb = {d: r.bpb for d, r in bpb_res.items()}
        gram = evaluate_grammar_pairs(model, tokenizer, device=dev, use_bf16=amp_enabled)
        comp = evaluate_completion_probes(model, tokenizer, device=dev, use_bf16=amp_enabled)
        samples = run_qualitative_suite(
            model,
            tokenizer,
            device=dev,
            max_new_tokens=cfg.sample_max_tokens,
            temperature=0.7,
            top_k=40,
            limit=cfg.sample_count,
        )
        greedy_samples = run_qualitative_suite(
            model,
            tokenizer,
            device=dev,
            max_new_tokens=min(cfg.sample_max_tokens, 80),
            temperature=0.0,
            top_k=None,
            limit=min(cfg.sample_count, 4),
        )
        probe_x, _ = loader.next_batch(device=dev)
        vitals = model.compute_health_vitals(probe_x[:1, :256])
        vitals["rep4_t07"] = _mean_rep4(samples)
        vitals["rep4_t0"] = _mean_rep4(greedy_samples)
        if anchor_bank is not None:
            cos_vals: list[float] = []
            with torch.no_grad():
                for a_ids, a_lens, a_embs in anchor_bank.iter_val(
                    max(1, cfg.latent_align_batch), max_items=256, device=dev
                ):
                    with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                        _, c_val = model.forward_latent_align(a_ids, a_lens, a_embs)
                    cos_vals.append(float(c_val.item()))
            if cos_vals:
                vitals["align_cos"] = round(sum(cos_vals) / len(cos_vals), 4)

        logger.log_eval(
            step=cur_step,
            tokens_seen=cur_tokens,
            mean_bpb=mean_bpb,
            domain_bpb=dom_bpb,
            grammar_acc=float(gram["accuracy"]),
            completion_acc=float(comp["accuracy"]),  # type: ignore[arg-type]
            vitals=vitals,
        )
        logger.log_samples(step=cur_step, tokens_seen=cur_tokens, samples=samples)
        dom_str = " ".join(f"{k}={v:.3f}" for k, v in sorted(dom_bpb.items()))
        loop_str = (
            (f" | loop_cos={vitals['loop_cos']:.3f}" if "loop_cos" in vitals else "")
            + (f" gate={vitals['loop_gate_mean']:.2f}" if "loop_gate_mean" in vitals else "")
            + (f" align_cos={vitals['align_cos']:.3f}" if "align_cos" in vitals else "")
        )
        print(
            f"[eval step={cur_step:,} tok={cur_tokens/1e6:.1f}M] mean_bpb={mean_bpb:.4f} "
            f"({dom_str}) | grammar={gram['accuracy']*100:.1f}% | 4-way={float(comp['accuracy'])*100:.1f}% | "  # type: ignore[arg-type]
            f"wRMS={vitals['max_w_rms']:.3f} actRMS={vitals['act_rms']:.1f} maxLogit={vitals['max_logit']:.1f} "
            f"rep4(T0/T.7)={vitals['rep4_t0']*100:.0f}%/{vitals['rep4_t07']*100:.0f}%{loop_str}",
            flush=True,
        )
        model.train()
        return mean_bpb

    if start_step == 0:
        run_eval_and_samples(0, 0)

    model.train()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_window = time.perf_counter()
    tok_window = 0
    loss_accum_log = 0.0
    steps_in_log = 0

    for step in range(start_step + 1, total_steps + 1):
        lr = wsd_lr(
            step - 1,
            total_steps=total_steps,
            peak_lr=cfg.peak_lr,
            min_lr=cfg.min_lr,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            decay_style=cfg.decay_style,
        )
        optimizer.set_lr_scale(lr / cfg.peak_lr)
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        for g_idx in range(cfg.grad_accum):
            if sft_cycle is not None and g_idx < n_sft_micro:
                x, y = sft_cycle.next_batch(device=dev)
            else:
                x, y = loader.next_batch(device=dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                _, loss = train_model(x, y)
                assert loss is not None
                scaled_loss = loss / cfg.grad_accum
            scaled_loss.backward()
            step_loss += float(scaled_loss.detach().item())

        if anchor_bank is not None and (step % max(1, cfg.latent_align_every) == 0):
            a_ids, a_lens, a_embs = anchor_bank.sample_train(cfg.latent_align_batch, device=dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                align_loss, _ = model.forward_latent_align(a_ids, a_lens, a_embs)
            (cfg.latent_align_weight * align_loss).backward()

        is_log_step = step % cfg.log_interval == 0 or step == total_steps
        max_layer_gn: float | None = None
        max_w_rms: float | None = None
        if is_log_step:
            max_layer_gn, max_w_rms = _step_vitals()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item())
        optimizer.step()

        tokens_seen += cfg.tokens_per_step
        tok_window += cfg.tokens_per_step
        loss_accum_log += step_loss
        steps_in_log += 1

        if is_log_step:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                vram_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
            else:
                vram_gb = 0.0
            now = time.perf_counter()
            dt = max(now - t_window, 1e-6)
            tok_s = tok_window / dt
            avg_loss = loss_accum_log / max(steps_in_log, 1)
            elapsed_s = now - t_run_start

            logger.log_step(
                step=step,
                tokens_seen=tokens_seen,
                train_loss=avg_loss,
                lr=lr,
                grad_norm=grad_norm,
                tok_per_sec=tok_s,
                vram_gb=vram_gb,
                elapsed_s=elapsed_s,
                max_layer_gn=max_layer_gn,
                max_w_rms=max_w_rms,
            )
            print(
                f"step {step:6d}/{total_steps} | tok {tokens_seen/1e6:7.2f}M | "
                f"loss {avg_loss:.4f} | lr {lr:.2e} | gn {grad_norm:.2f} (max {max_layer_gn or 0.0:.2f}) | "
                f"wRMS {max_w_rms or 0.0:.3f} | {tok_s:8,.0f} tok/s | vram {vram_gb:.2f}GB",
                flush=True,
            )
            t_window = now
            tok_window = 0
            loss_accum_log = 0.0
            steps_in_log = 0

        if step % cfg.eval_interval == 0 or step == total_steps:
            mean_bpb = run_eval_and_samples(step, tokens_seen)
            if mean_bpb < best_bpb:
                best_bpb = mean_bpb
                _save_checkpoint(
                    run_root / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    step=step,
                    tokens_seen=tokens_seen,
                    best_bpb=best_bpb,
                    train_cfg=cfg,
                )
            _save_checkpoint(
                latest_ckpt,
                model=model,
                optimizer=optimizer,
                step=step,
                tokens_seen=tokens_seen,
                best_bpb=best_bpb,
                train_cfg=cfg,
            )
            t_window = time.perf_counter()
            tok_window = 0

        if cfg.save_interval > 0 and step % cfg.save_interval == 0:
            _save_checkpoint(
                run_root / f"ckpt_step_{step:06d}.pt",
                model=model,
                optimizer=optimizer,
                step=step,
                tokens_seen=tokens_seen,
                best_bpb=best_bpb,
                train_cfg=cfg,
            )

    print(
        f"\nFinished {cfg.run_name}: {tokens_seen/1e6:.2f}M tokens in "
        f"{(time.perf_counter() - t_run_start)/60:.1f} min | best_bpb={best_bpb:.4f}",
        flush=True,
    )
    return run_root
