"""Unit tests for Multi-Token Prediction (MTP) and prelude/loop latent semantic alignment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from pyrenoia.model import ModelConfig, PyrenoiaLM
from pyrenoia.tokenizer import train_bpe_tokenizer
from pyrenoia.train.trainer import TrainConfig, train_pretrain


def test_mtp_heads_train_vs_eval_and_zero_inference_overhead() -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(
        name="tiny-mtp",
        vocab_size=128,
        max_seq_len=64,
        n_layer=8,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_loops=2,
        loop_start=2,
        loop_end=4,
        loop_step_embed=True,
        loop_mode="gru",
        mtp_heads=2,
        mtp_loss_weight=0.2,
    )
    m = PyrenoiaLM(cfg)
    x = torch.randint(0, 128, (2, 16))
    y = torch.randint(0, 128, (2, 16))

    m.eval()
    logits_no_tgt, loss_none = m(x)
    logits_eval, loss_eval_ntp = m(x, y)
    assert loss_none is None
    assert loss_eval_ntp is not None
    assert torch.allclose(logits_no_tgt, logits_eval, atol=1e-5)

    m.train()
    _, loss_train_mtp = m(x, y)
    assert loss_train_mtp is not None
    assert float(loss_train_mtp.item()) > float(loss_eval_ntp.item())
    loss_train_mtp.backward()
    assert m.mtp_heads is not None
    for head in m.mtp_heads:
        for p in head.parameters():
            assert p.grad is not None


def test_forward_latent_align_targets_core_only() -> None:
    torch.manual_seed(13)
    cfg = ModelConfig(
        name="tiny-align",
        vocab_size=128,
        max_seq_len=64,
        n_layer=8,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_loops=2,
        loop_start=2,
        loop_end=4,
        loop_step_embed=True,
        loop_mode="gru",
        latent_align_dim=32,
    )
    m = PyrenoiaLM(cfg)
    idx = torch.randint(0, 128, (3, 12))
    lengths = torch.tensor([5, 9, 12], dtype=torch.long)
    tgt = torch.randn(3, 32)
    loss, cos = m.forward_latent_align(idx, lengths, tgt)
    assert torch.isfinite(loss) and -1.0 <= float(cos) <= 1.0
    loss.backward()

    assert m.tok_emb.weight.grad is not None
    assert m.blocks[0].attn.o_proj.weight.grad is not None  # prelude
    assert m.blocks[2].attn.o_proj.weight.grad is not None  # loop core
    assert m.latent_align_proj is not None and m.latent_align_proj.weight.grad is not None
    # Coda layers (blocks[4:]) must NOT be touched by forward_latent_align
    assert m.blocks[4].attn.o_proj.weight.grad is None


def test_train_pretrain_smoke_with_mtp_and_latent_anchors(tmp_path: Path) -> None:
    corpus = [
        "alpha beta gamma delta epsilon zeta eta theta " * 8,
        "one two three four five six seven eight nine ten " * 8,
    ]
    tok_path = tmp_path / "tokenizer.json"
    tok = train_bpe_tokenizer(corpus, vocab_size=256, output_path=tok_path)

    shards_dir = tmp_path / "shards"
    ddir = shards_dir / "edu-en"
    ddir.mkdir(parents=True, exist_ok=True)
    ids: list[int] = []
    for s in corpus:
        ids.extend(tok.encode(s))
    arr = np.asarray(ids * 12, dtype=np.uint16)
    arr.tofile(ddir / "train_00000.bin")
    arr.tofile(ddir / "val_00000.bin")
    manifest = {
        "vocab_size": tok.vocab_size,
        "domains": {
            "edu-en": {
                "train": {"tokens": int(arr.size), "utf8_bytes": int(arr.size * 3), "shards": ["train_00000.bin"]},
                "val": {"tokens": int(arr.size), "utf8_bytes": int(arr.size * 3), "shards": ["val_00000.bin"]},
            }
        },
    }
    (shards_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    anchor_dir = tmp_path / "anchors"
    anchor_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for split, n in (("train", 16), ("val", 8)):
        np.save(anchor_dir / f"{split}_ids.npy", rng.integers(0, 256, size=(n, 32), dtype=np.uint16))
        np.save(anchor_dir / f"{split}_lens.npy", rng.integers(8, 32, size=(n,), dtype=np.int32))
        embs = rng.normal(size=(n, 32)).astype(np.float16)
        np.save(anchor_dir / f"{split}_embs.npy", embs)

    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text(
        "name: tiny-mtp-align\n"
        "vocab_size: 256\n"
        "max_seq_len: 64\n"
        "n_layer: 6\n"
        "d_model: 64\n"
        "n_heads: 4\n"
        "n_kv_heads: 2\n"
        "d_ff: 128\n"
        "n_loops: 2\n"
        "loop_start: 1\n"
        "loop_end: 3\n"
        "loop_step_embed: true\n"
        "loop_mode: gru\n"
        "mtp_heads: 2\n"
        "mtp_loss_weight: 0.2\n"
        "latent_align_dim: 32\n",
        encoding="utf-8",
    )

    cfg = TrainConfig(
        run_name="smoke_mtp_align",
        model_config=str(model_yaml),
        optimizer="muon",
        total_tokens=128,
        seq_len=32,
        micro_batch=2,
        grad_accum=1,
        compile_model=False,
        log_interval=1,
        eval_interval=2,
        eval_val_batches=1,
        sample_count=1,
        sample_max_tokens=8,
        save_interval=10,
        latent_align_dir=str(anchor_dir),
        latent_align_weight=0.25,
        latent_align_batch=4,
        latent_align_every=1,
        mixture={"edu-en": 1.0},
    )
    run_dir = train_pretrain(
        cfg,
        shards_dir=shards_dir,
        tokenizer_path=tok_path,
        runs_dir=tmp_path / "runs",
        device=torch.device("cpu"),
    )
    evals = [json.loads(ln) for ln in (run_dir / "evals.jsonl").read_text().splitlines() if ln.strip()]
    assert len(evals) >= 2
    assert "align_cos" in evals[-1]
