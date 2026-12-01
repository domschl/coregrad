#!/usr/bin/env python3
"""Gate 4 (Phase 5.3A) WSD Trainer for pyrenoia-Byte (H-Net Dynamic UTF-8 Patching + Outer GRU)."""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from pyrenoia.config import REPO_ROOT, load_local_paths
from pyrenoia.data import MixtureDataLoader
from pyrenoia.eval import (
    evaluate_completion_probes,
    evaluate_grammar_pairs,
    evaluate_validation_bpb,
    run_qualitative_suite,
    summarize_bpb,
)
from pyrenoia.model.hnet import HNetConfig, PyrenoiaByteLM
from pyrenoia.tokenizer.byte_tok import ByteTokenizer
from pyrenoia.train.monitor import RunLogger
from pyrenoia.train.optim import build_optimizer
from pyrenoia.train.schedule import wsd_lr
from pyrenoia.train.trainer import _PackedSFTCycle

_CHUNK_PROBES = (
    "The quick brown fox jumps over the lazy dog.",
    "def fib(n): return n if n <= 1 else fib(n - 1) + fib(n - 2)",
    "prove([ x : treldon, treldon -> plendor ], x : plendor)",
)

_MULTILINGUAL_CHUNK_PROBES = (
    "The quick brown fox jumps over the lazy dog.",
    "Die schnelle braune Füchsin springt über den faulen Hund.",
    "Le renard brun rapide saute par-dessus le chien paresseux.",
    "Gallia est omnis divisa in partes tres.",
    "ἄνδρα μοι ἔννεπε, μοῦσα, πολύτροπον, ὃς μάλα πολλὰ πλάγχθη.",
    "الثعلب البني السريع يقفز فوق الكلب الكسول.",
    "आर्यभटः एकः महान् गणितज्ञः ज्योतिर्विदः च आसीत्।",
    "༄༅༎མཁས་པའི་ཚུལ་ལ་འཇུག་པའི་སྒོ་ཞེས་བྱ་བའི་བསྟན་བཅོས་བཞུགས་སོ།",
    "敏捷的棕色狐狸跳过了懒惰的狗。",
)


def _parse_mixture(spec: str | None) -> dict[str, float]:
    if not spec:
        return {"edu-en": 0.45, "cosmo": 0.25, "code-starcoder": 0.17, "finemath": 0.13}
    weights: dict[str, float] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            k, v = item.split("=", 1)
            weights[k.strip()] = float(v.strip())
        else:
            weights[item] = 1.0
    total = sum(weights.values())
    if total <= 0:
        raise ValueError(f"Invalid mixture weights: {spec!r}")
    return {k: v / total for k, v in weights.items()}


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Train pyrenoia-Byte (H-Net + Outer GRU) on UTF-8 byte shards.")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_32m_hnet_gru.yaml"))
    parser.add_argument("--run-name", type=str, default="gate4_32m_hnet_gru_1.2gb")
    parser.add_argument("--total-bytes", type=int, default=1_200_000_000, help="Total UTF-8 bytes (~300M BPE tok)")
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--micro-batch", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--peak-lr", type=float, default=8.0e-4)
    parser.add_argument("--min-lr", type=float, default=8.0e-5)
    parser.add_argument("--muon-lr", type=float, default=0.015)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-fraction", type=float, default=0.04)
    parser.add_argument("--decay-fraction", type=float, default=0.20)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--eval-interval", type=int, default=300)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--compile-blocks", action="store_true", help="torch.compile enc/core/dec blocks")
    parser.add_argument("--shards-dir", type=Path, default=None)
    parser.add_argument(
        "--mixture",
        type=str,
        default=None,
        help="Comma-separated domain=weight pairs (e.g. 'en=0.25,ru=0.25,ar=0.25,zh=0.25')",
    )
    parser.add_argument("--multilingual-probes", action="store_true", help="Show multi-script UTF-8 chunk probes")
    parser.add_argument("--resume", action="store_true", help="Resume from runs/<run_name>/latest.pt")
    parser.add_argument("--init-from", type=Path, default=None, help="Branch weights from an existing checkpoint")
    parser.add_argument("--init-optimizer", action="store_true", help="Also inherit optimizer state from --init-from")
    parser.add_argument("--decay-only", action="store_true", help="Run pure cosine decay (warmup=0, decay=100%%)")
    parser.add_argument("--interleave-sft-jsonl", type=Path, default=None, help="Packed SFT JSONL to interleave")
    parser.add_argument("--interleave-ratio", type=float, default=0.5, help="Fraction of microbatches from SFT JSONL")
    parser.add_argument(
        "--target-bits-per-chunk",
        type=float,
        default=None,
        help="Override HNetConfig.target_bits_per_chunk (>0 enables per-sequence entropy-adaptive routing)",
    )
    parser.add_argument("--group", type=str, default=None, help="Optional experiment group name for dashboard overlays")
    args = parser.parse_args()

    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    paths = load_local_paths()
    shards_root = args.shards_dir or (paths.data_dir / "byte_shards")
    run_root = paths.runs_dir / args.run_name
    run_root.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    torch.manual_seed(args.seed)
    tokenizer = ByteTokenizer()

    mcfg_path = args.model_config if args.model_config.is_absolute() else (REPO_ROOT / args.model_config)
    mcfg = HNetConfig.from_yaml(
        mcfg_path,
        max_seq_len=max(args.seq_len, 4096),
        target_bits_per_chunk=args.target_bits_per_chunk,
    )
    model = PyrenoiaByteLM(mcfg).to(dev)
    raw_enc = list(model.enc_blocks)
    raw_core = list(model.core_blocks)
    raw_dec = list(model.dec_blocks)
    raw_mid_enc = list(model.mid_enc_blocks) if model.mid_enc_blocks is not None else []
    raw_mid_dec = list(model.mid_dec_blocks) if model.mid_dec_blocks is not None else []
    comp_enc: list[torch.nn.Module] | None = None
    comp_core: list[torch.nn.Module] | None = None
    comp_dec: list[torch.nn.Module] | None = None
    comp_mid_enc: list[torch.nn.Module] | None = None
    comp_mid_dec: list[torch.nn.Module] | None = None
    if args.compile_blocks and dev.type == "cuda":
        # Compile only for the fixed training global state (grad=True, bf16=True); swap back to
        # raw eager blocks during eval/generation so variable eval lengths never exhaust recompile_limit.
        comp_enc = [torch.compile(b) for b in raw_enc]
        comp_core = [torch.compile(b, dynamic=True) for b in raw_core]
        comp_dec = [torch.compile(b) for b in raw_dec]
        comp_mid_enc = [torch.compile(b, dynamic=True) for b in raw_mid_enc]
        comp_mid_dec = [torch.compile(b, dynamic=True) for b in raw_mid_dec]

    def _set_compiled(enabled: bool) -> None:
        if comp_enc is None or comp_core is None or comp_dec is None:
            return
        src_e, src_c, src_d = (comp_enc, comp_core, comp_dec) if enabled else (raw_enc, raw_core, raw_dec)
        for i, b in enumerate(src_e):
            model.enc_blocks[i] = b  # type: ignore[assignment]
        for i, b in enumerate(src_c):
            model.core_blocks[i] = b  # type: ignore[assignment]
        for i, b in enumerate(src_d):
            model.dec_blocks[i] = b  # type: ignore[assignment]
        if model.mid_enc_blocks is not None and comp_mid_enc is not None:
            for i, b in enumerate(comp_mid_enc if enabled else raw_mid_enc):
                model.mid_enc_blocks[i] = b  # type: ignore[assignment]
        if model.mid_dec_blocks is not None and comp_mid_dec is not None:
            for i, b in enumerate(comp_mid_dec if enabled else raw_mid_dec):
                model.mid_dec_blocks[i] = b  # type: ignore[assignment]
    optimizer = build_optimizer(
        model,
        optimizer_type=args.optimizer,
        lr=args.peak_lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
    )

    mixture = _parse_mixture(args.mixture)
    bytes_per_step = args.seq_len * args.micro_batch * args.grad_accum
    total_steps = max(1, args.total_bytes // bytes_per_step)
    if args.decay_only:
        warmup_steps = 0
        decay_steps = total_steps
    else:
        warmup_steps = int(total_steps * args.warmup_fraction)
        decay_steps = int(total_steps * args.decay_fraction)

    start_step = 0
    bytes_seen = 0
    best_bpb = float("inf")
    latest_ckpt = run_root / "latest.pt"
    if args.resume and latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0))
        bytes_seen = int(ckpt.get("tokens_seen", start_step * bytes_per_step))
        best_bpb = float(ckpt.get("best_bpb", float("inf")))
        print(f"[resume] Loaded {latest_ckpt} at step={start_step:,} ({bytes_seen/1e6:.2f}MB)", flush=True)
    elif args.init_from is not None:
        init_p = args.init_from if args.init_from.is_absolute() else (REPO_ROOT / args.init_from)
        ckpt = torch.load(init_p, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if args.init_optimizer and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        print(
            f"[init-from] Loaded weights"
            f"{' + optimizer' if args.init_optimizer else ''} from {init_p}",
            flush=True,
        )

    loader = MixtureDataLoader(
        shards_root,
        weights=mixture,
        seq_len=args.seq_len,
        batch_size=args.micro_batch,
        seed=args.seed + start_step,
        split="train",
    )
    sft_cycle: _PackedSFTCycle | None = None
    sft_micro = 0
    if args.interleave_sft_jsonl is not None:
        sft_p = (
            args.interleave_sft_jsonl
            if args.interleave_sft_jsonl.is_absolute()
            else (REPO_ROOT / args.interleave_sft_jsonl)
        )
        sft_cycle = _PackedSFTCycle(
            sft_p,
            tokenizer,  # type: ignore[arg-type]
            seq_len=args.seq_len,
            batch_size=args.micro_batch,
            seed=args.seed + 777 + start_step,
        )
        sft_micro = max(1, min(args.grad_accum - 1, round(args.grad_accum * args.interleave_ratio)))
        print(
            f"[interleave] Loaded {sft_cycle.n_examples:,} SFT examples -> {len(sft_cycle.rows):,} packed rows "
            f"({sft_micro}/{args.grad_accum} microbatches/step)",
            flush=True,
        )
    logger = RunLogger(
        run_root,
        meta={
            "name": args.run_name,
            "model": mcfg.name,
            "params": model.num_parameters(),
            "non_emb_params": model.num_parameters(non_embedding=True),
            "optimizer": args.optimizer,
            "total_tokens": args.total_bytes,
            "total_steps": total_steps,
            "tokens_per_step": bytes_per_step,
            "seq_len": args.seq_len,
            "peak_lr": args.peak_lr,
            "mixture": mixture,
            "byte_mode": True,
            **({"group": args.group} if args.group else {}),
        },
    )

    print(
        f"Starting {args.run_name} | {mcfg.name} ({model.num_parameters()/1e6:.2f}M params, "
        f"{model.num_parameters(non_embedding=True)/1e6:.2f}M non-emb, eff_L={mcfg.effective_layers}) | "
        f"opt={args.optimizer} | steps={start_step}..{total_steps:,} ({bytes_per_step:,} B/step -> {args.total_bytes/1e6:,.1f}MB) | "
        f"target_R={mcfg.target_ratio} | device={dev}",
        flush=True,
    )

    amp_enabled = dev.type == "cuda"
    t_run_start = time.perf_counter()

    def _step_vitals() -> tuple[float, float]:
        max_lgn = 0.0
        max_w = 0.0
        for name, p in model.named_parameters():
            if p.grad is not None:
                max_lgn = max(max_lgn, float(p.grad.detach().float().norm().item()))
            if p.ndim >= 2 and "tok_emb" not in name and "lm_head" not in name and "router." not in name:
                max_w = max(max_w, float(p.detach().float().pow(2).mean().sqrt().item()))
        return max_lgn, max_w

    def _save(path: Path, step: int, bytes_seen: int) -> None:
        tmp = path.with_suffix(".pt.tmp")
        clean_sd = {k.replace("._orig_mod.", "."): v for k, v in model.state_dict().items()}
        torch.save(
            {
                "step": step,
                "tokens_seen": bytes_seen,
                "best_bpb": best_bpb,
                "model_type": "hnet_byte",
                "model_config": asdict(mcfg),
                "model_state_dict": clean_sd,
                "optimizer_state_dict": optimizer.state_dict(),
            },
            tmp,
        )
        tmp.replace(path)

    def run_eval(cur_step: int, cur_bytes: int) -> float:
        _set_compiled(False)
        model.eval()
        # Evaluate ~524k UTF-8 bytes/domain (~131k BPE tokens/domain, matching BPE eval window!)
        eval_mb = min(args.micro_batch, 4)
        eval_batches = max(1, (32 * 4) // eval_mb)
        bpb_res = evaluate_validation_bpb(
            model,
            shards_root,
            device=dev,
            seq_len=min(args.seq_len, 4096),
            batch_size=eval_mb,
            max_batches_per_domain=eval_batches,
            use_bf16=amp_enabled,
        )
        summary = summarize_bpb(bpb_res)
        dom_bpb = {d: r.bpb for d, r in bpb_res.items()}
        trained_doms = [d for d in mixture if d in dom_bpb]
        if trained_doms:
            mean_bpb = sum(dom_bpb[d] for d in trained_doms) / len(trained_doms)
        else:
            mean_bpb = float(summary["mean_bpb"])  # type: ignore[arg-type]
        gram = evaluate_grammar_pairs(model, tokenizer, device=dev, use_bf16=amp_enabled)
        comp = evaluate_completion_probes(model, tokenizer, device=dev, use_bf16=amp_enabled)
        samples = run_qualitative_suite(
            model, tokenizer, device=dev, max_new_tokens=240, temperature=0.7, top_k=40, limit=4
        )
        greedy = run_qualitative_suite(
            model, tokenizer, device=dev, max_new_tokens=200, temperature=0.0, top_k=None, limit=3
        )
        probe_x, _ = loader.next_batch(device=dev)
        vitals = model.compute_health_vitals(probe_x[:1, :1024])
        vitals["rep4_t07"] = _mean_rep4(samples)
        vitals["rep4_t0"] = _mean_rep4(greedy)

        logger.log_eval(
            step=cur_step,
            tokens_seen=cur_bytes,
            mean_bpb=mean_bpb,
            domain_bpb=dom_bpb,
            grammar_acc=float(gram["accuracy"]),
            completion_acc=float(comp["accuracy"]),  # type: ignore[arg-type]
            vitals=vitals,
        )
        logger.log_samples(step=cur_step, tokens_seen=cur_bytes, samples=samples)
        dom_str = " ".join(f"{k}={v:.3f}" for k, v in sorted(dom_bpb.items()))
        print(
            f"[eval step={cur_step:,} B={cur_bytes/1e6:.1f}M] mean_bpb={mean_bpb:.4f} ({dom_str}) | "
            f"grammar={gram['accuracy']*100:.1f}% | 4-way={float(comp['accuracy'])*100:.1f}% | "  # type: ignore[arg-type]
            f"R={vitals['compression_ratio']:.2f} wRMS={vitals['max_w_rms']:.3f} actRMS={vitals['act_rms']:.1f} "
            f"rep4(T0/T.7)={vitals['rep4_t0']*100:.0f}%/{vitals['rep4_t07']*100:.0f}% | "
            f"loop_cos={vitals['loop_cos']:.3f} gate={vitals['loop_gate_mean']:.2f}",
            flush=True,
        )
        probes = _MULTILINGUAL_CHUNK_PROBES if args.multilingual_probes else _CHUNK_PROBES
        for p_txt in probes:
            chunks = model.inspect_chunks(p_txt, tokenizer, dev)
            preview = "|".join(chunks)
            print(f"  [chunks R={len(p_txt.encode('utf-8'))/max(len(chunks),1):.2f}] {preview}", flush=True)
        model.train()
        _set_compiled(True)
        return mean_bpb

    if start_step == 0:
        run_eval(0, 0)
    model.train()
    _set_compiled(True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    t_win = time.perf_counter()
    bytes_win = 0
    ce_win = 0.0
    ratio_win = 0.0
    steps_win = 0

    for step in range(start_step + 1, total_steps + 1):
        lr = wsd_lr(
            step - 1,
            total_steps=total_steps,
            peak_lr=args.peak_lr,
            min_lr=args.min_lr,
            warmup_steps=warmup_steps,
            decay_steps=decay_steps,
            decay_style="cosine",
        )
        optimizer.set_lr_scale(lr / args.peak_lr)
        optimizer.zero_grad(set_to_none=True)

        step_ce = 0.0
        step_r = 0.0
        for mb_i in range(args.grad_accum):
            if sft_cycle is not None and mb_i < sft_micro:
                x, y = sft_cycle.next_batch(device=dev)
            else:
                x, y = loader.next_batch(device=dev)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_enabled):
                _, loss, aux = model(x, y, return_aux=True)  # type: ignore[misc]
                assert loss is not None
                (loss / args.grad_accum).backward()
            step_ce += float(aux["ce_loss"]) / args.grad_accum
            step_r += float(aux["compression_ratio"]) / args.grad_accum

        is_log = step % args.log_interval == 0 or step == total_steps
        max_lgn: float | None = None
        max_w: float | None = None
        if is_log:
            max_lgn, max_w = _step_vitals()

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        bytes_seen += bytes_per_step
        bytes_win += bytes_per_step
        ce_win += step_ce
        ratio_win += step_r
        steps_win += 1

        if is_log:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                vram_gb = torch.cuda.max_memory_allocated(dev) / (1024**3)
            else:
                vram_gb = 0.0
            now = time.perf_counter()
            b_per_s = bytes_win / max(now - t_win, 1e-6)
            avg_ce = ce_win / max(steps_win, 1)
            avg_bpb = avg_ce / math.log(2.0)
            avg_r = ratio_win / max(steps_win, 1)
            logger.log_step(
                step=step,
                tokens_seen=bytes_seen,
                train_loss=avg_ce,
                lr=lr,
                grad_norm=grad_norm,
                tok_per_sec=b_per_s,
                vram_gb=vram_gb,
                elapsed_s=now - t_run_start,
                max_layer_gn=max_lgn,
                max_w_rms=max_w,
            )
            print(
                f"step {step:5d}/{total_steps} | B {bytes_seen/1e6:7.2f}M | ce {avg_ce:.4f} (bpb {avg_bpb:.3f}) | "
                f"R {avg_r:.2f} | lr {lr:.2e} | gn {grad_norm:.2f} | wRMS {max_w or 0.0:.3f} | "
                f"{b_per_s:9,.0f} B/s | vram {vram_gb:.2f}GB",
                flush=True,
            )
            t_win = now
            bytes_win = 0
            ce_win = 0.0
            ratio_win = 0.0
            steps_win = 0

        if step % args.eval_interval == 0 or step == total_steps:
            mean_bpb = run_eval(step, bytes_seen)
            if mean_bpb < best_bpb:
                best_bpb = mean_bpb
                _save(run_root / "best.pt", step, bytes_seen)
            _save(run_root / "latest.pt", step, bytes_seen)
            t_win = time.perf_counter()
            bytes_win = 0

    print(
        f"\nFinished {args.run_name}: {bytes_seen/1e6:.2f}MB UTF-8 in {(time.perf_counter() - t_run_start)/60:.1f} min | "
        f"best_bpb={best_bpb:.4f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
