"""Phase 4A unit tests: looped/recursive Transformer configs, Muon exclusion, and KV-bank compatibility."""

from __future__ import annotations

from pathlib import Path

import torch

from pyrenoia.model import ModelConfig, PyrenoiaLM
from pyrenoia.model.memory_bridge import encode_kv_passage, forward_with_kv_bank
from pyrenoia.train.optim import build_optimizer

ROOT = Path(__file__).resolve().parents[1]


def test_25m_configs_are_iso_parameter_and_valid() -> None:
    cfg_dense = ModelConfig.from_yaml(ROOT / "configs" / "model_25m_dense.yaml")
    cfg_l12 = ModelConfig.from_yaml(ROOT / "configs" / "model_25m_looped12.yaml")
    cfg_l14 = ModelConfig.from_yaml(ROOT / "configs" / "model_25m_looped14.yaml")

    assert cfg_dense.effective_layers == 12
    assert cfg_l12.effective_layers == 12
    assert cfg_l14.effective_layers == 14

    with torch.device("meta"):
        p_dense = PyrenoiaLM(cfg_dense).num_parameters()
        p_l12 = PyrenoiaLM(cfg_l12).num_parameters()
        p_l14 = PyrenoiaLM(cfg_l14).num_parameters()

    assert 24_000_000 <= p_dense <= 27_000_000
    assert 24_000_000 <= p_l12 <= 27_000_000
    assert 24_000_000 <= p_l14 <= 27_000_000
    # Looped12 and Looped14 share exact same 6 unique blocks (differ only by 512 floats in loop_emb)
    assert abs(p_l14 - p_l12) == 512

    cfg_45l14 = ModelConfig.from_yaml(ROOT / "configs" / "model_45m_looped14.yaml")
    assert cfg_45l14.effective_layers == 14
    with torch.device("meta"):
        p_45l14 = PyrenoiaLM(cfg_45l14).num_parameters()
    assert 44_000_000 <= p_45l14 <= 46_000_000


def test_looped_forward_backward_muon_and_kv_bank_identity() -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(
        name="tiny-looped",
        vocab_size=128,
        max_seq_len=64,
        n_layer=6,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_loops=3,
        loop_start=1,
        loop_end=5,
        loop_step_embed=True,
    )
    assert cfg.effective_layers == 14
    model = PyrenoiaLM(cfg)
    assert model.loop_emb is not None and model.loop_emb.shape == (3, 64)

    # loop_emb must be routed to AdamW (not Muon)
    opt = build_optimizer(model, optimizer_type="muon", lr=1e-3, muon_lr=0.02, use_fused=False)
    muon_ids = {id(p) for pg in opt.optimizers[0].param_groups for p in pg["params"]}
    assert id(model.loop_emb) not in muon_ids

    x = torch.randint(0, 128, (2, 12))
    y = torch.randint(0, 128, (2, 12))
    _, loss = model(x, y)
    assert loss is not None
    loss.backward()
    assert model.loop_emb.grad is not None and model.loop_emb.grad.abs().sum().item() > 0.0

    # Verify KV-bank injection matches full joint prefill on looped model too!
    model.eval()
    p_ids = torch.randint(0, 128, (1, 10))
    q_ids = torch.randint(0, 128, (1, 6))
    with torch.no_grad():
        full_logits, _ = model(torch.cat([p_ids, q_ids], dim=1))
        kv_bank = encode_kv_passage(model, p_ids)
        assert len(kv_bank) == 14
        kv_logits, _ = forward_with_kv_bank(model, q_ids, kv_bank=kv_bank)
    assert torch.allclose(full_logits[:, 10:, :], kv_logits, atol=1e-5)


def test_gru_loop_and_rms_add_with_health_vitals() -> None:
    torch.manual_seed(9)
    for mode in ("rms_add", "gru"):
        cfg = ModelConfig(
            name=f"tiny-{mode}",
            vocab_size=128,
            max_seq_len=64,
            n_layer=6,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            n_loops=3,
            loop_start=1,
            loop_end=5,
            loop_step_embed=True,
            loop_mode=mode,
        )
        m = PyrenoiaLM(cfg)
        x = torch.randint(0, 128, (2, 12))
        y = torch.randint(0, 128, (2, 12))
        _, loss = m(x, y)
        assert loss is not None and torch.isfinite(loss)
        loss.backward()
        assert m.loop_emb is not None and m.loop_emb.grad is not None
        if mode == "gru":
            assert m.loop_gate_proj.weight.grad is not None
            assert m.loop_in_proj.weight.grad is not None
        vitals = m.compute_health_vitals(x[:1])
        assert vitals["max_w_rms"] > 0.0 and vitals["act_rms"] > 0.0
        assert "loop_cos" in vitals
        if mode == "gru":
            assert 0.0 < vitals["loop_gate_mean"] < 1.0


def test_nested_gru_fast_slow_loop_and_optimizer_decay() -> None:
    from pyrenoia.train.optim import build_optimizer

    torch.manual_seed(11)
    cfg = ModelConfig(
        name="tiny-nested-gru",
        vocab_size=128,
        max_seq_len=64,
        n_layer=12,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_loops=2,
        inner_loops=2,
        inner_split=2,
        loop_start=4,
        loop_end=8,
        loop_step_embed=True,
        loop_mode="nested_gru",
    )
    assert cfg.effective_layers == 20
    m = PyrenoiaLM(cfg)
    assert len(m.iter_execution_steps()) == 20

    x = torch.randint(0, 128, (2, 12))
    y = torch.randint(0, 128, (2, 12))
    _, loss = m(x, y)
    assert loss is not None and torch.isfinite(loss)
    loss.backward()

    assert m.loop_emb is not None and m.loop_emb.grad is not None
    assert m.outer_loop_emb is not None and m.outer_loop_emb.grad is not None
    assert m.loop_fast_gate_proj.weight.grad is not None
    assert m.loop_slow_gate_proj.weight.grad is not None

    vitals = m.compute_health_vitals(x[:1])
    for key in ("loop_cos", "loop_gate_mean", "fast_loop_cos", "fast_gate_mean", "slow_gate_mean"):
        assert key in vitals

    opt = build_optimizer(m, optimizer_type="muon", lr=8e-4, muon_lr=0.015, weight_decay=0.05)
    adam_groups = opt.optimizers[1].param_groups
    decay_ids = {id(p) for p in adam_groups[0]["params"]}
    assert id(m.loop_emb) in decay_ids
    assert id(m.outer_loop_emb) in decay_ids
