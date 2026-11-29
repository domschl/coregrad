"""Unit tests for Gate 4 coregrad-Byte (ByteTokenizer + H-Net dynamic patching + Outer GRU)."""

from __future__ import annotations

import torch

from coregrad.model.hnet import CoreGradByteLM, HNetConfig, parallel_ema_scan
from coregrad.tokenizer.byte_tok import BYTE_VOCAB_SIZE, ByteTokenizer
from coregrad.tokenizer.special_tokens import CALL_END, CALL_START, USER_END, USER_START
from coregrad.train.optim import build_optimizer


def test_byte_tokenizer_multiscript_and_special_tokens() -> None:
    tok = ByteTokenizer()
    assert tok.vocab_size == BYTE_VOCAB_SIZE == 288
    sample = (
        f"{USER_START}EN hello · DE Über · RU Привет · AR مرحبا · HI नमस्ते · ZH 你好 · JA こんにちは{USER_END}"
        f"{CALL_START}calc(expr=\"1..5 |> sum\"){CALL_END}"
    )
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    assert ids[0] == tok.bos_id
    assert ids[-1] == tok.eos_id
    assert tok.token_to_id(USER_START) in ids
    assert tok.token_to_id(CALL_START) in ids
    # Exact round-trip with special tokens preserved
    assert tok.decode(ids[1:-1], skip_special_tokens=False) == sample
    # Clean strip of special tokens
    plain = tok.decode(ids, skip_special_tokens=True)
    assert USER_START not in plain and "Привет" in plain and "你好" in plain and "مرحبا" in plain


def test_parallel_ema_scan_matches_sequential_exact() -> None:
    torch.manual_seed(7)
    z = torch.randn(3, 65, 16)
    p = torch.rand(3, 65).clamp(0.05, 0.95)
    p[:, 0] = 1.0

    fast = parallel_ema_scan(z, p)
    # Reference sequential EMA
    ref = torch.zeros_like(z)
    ref[:, 0] = z[:, 0]
    for m in range(1, z.size(1)):
        pm = p[:, m].unsqueeze(-1)
        ref[:, m] = pm * z[:, m] + (1.0 - pm) * ref[:, m - 1]
    assert torch.allclose(fast, ref, atol=1e-5)


def test_hnet_strict_causality_and_router_gradient_flow() -> None:
    torch.manual_seed(42)
    cfg = HNetConfig(
        name="tiny-hnet",
        vocab_size=BYTE_VOCAB_SIZE,
        max_seq_len=128,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        n_enc=1,
        n_core=2,
        n_loops=2,
        n_dec=1,
        window_size=32,
        target_ratio=4.0,
    )
    model = CoreGradByteLM(cfg)
    x = torch.randint(32, 122, (2, 48))
    y = torch.randint(32, 122, (2, 48))

    # 1. Strict causality check: modifying byte t=24 must NOT change logits for any position < 24
    model.eval()
    x_mod = x.clone()
    x_mod[:, 24:] = (x_mod[:, 24:] + 13) % 256
    with torch.no_grad():
        logits_a, _ = model(x)
        logits_b, _ = model(x_mod)
    max_prefix_diff = float((logits_a[:, :24] - logits_b[:, :24]).abs().max().item())
    assert max_prefix_diff < 1e-5, f"Causality leak detected: max diff={max_prefix_diff}"

    # 2. End-to-end gradient flow into H-Net router (q_proj, k_proj), global core, and byte enc/dec
    model.train()
    _logits, loss, aux = model(x, y, return_aux=True)  # type: ignore[misc]
    assert loss is not None and torch.isfinite(loss)
    assert aux["compression_ratio"] >= 1.0
    loss.backward()
    for pname in (
        "router.q_proj.weight",
        "router.k_proj.weight",
        "enc_blocks.0.attn.q_proj.weight",
        "core_blocks.0.attn.q_proj.weight",
        "loop_gate_proj.weight",
        "dec_blocks.0.attn.q_proj.weight",
    ):
        p = dict(model.named_parameters())[pname]
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on {pname}"

    # 3. Generation & chunk inspection smoke test
    tok = ByteTokenizer()
    chunks = model.inspect_chunks("Hello coregrad!", tok, device=torch.device("cpu"))
    assert "".join(chunks) == "Hello coregrad!"
    gen = model.generate(x[:1, :8], max_new_tokens=6, temperature=0.0)
    assert gen.shape == (1, 14)

    # 4. UTF-8 FSM sampling guard guarantees 100% strict UTF-8 validity even at high temperature on random weights
    torch.manual_seed(99)
    prompt_ids = torch.tensor([tok.encode("Hello ")], dtype=torch.long)
    sampled = model.generate(prompt_ids, max_new_tokens=64, temperature=1.5, top_k=None, enforce_utf8=True)[0].tolist()
    # Strip any incomplete trailing multi-byte sequence at the exact max_new_tokens cutoff, then verify strict UTF-8
    raw_bytes = bytearray()
    for tid in sampled:
        if tid < 256:
            raw_bytes.append(tid)
        else:
            raw_bytes.decode("utf-8", errors="strict")
            raw_bytes.clear()
    # Allow at most 3 trailing incomplete bytes cut off right at max_new_tokens
    for trim in range(4):
        try:
            bytes(raw_bytes[: len(raw_bytes) - trim]).decode("utf-8", errors="strict")
            break
        except UnicodeDecodeError:
            if trim == 3:
                raise


def test_hnet_v2_asymmetric_and_causal_conv_strict_causality() -> None:
    torch.manual_seed(123)
    cfg = HNetConfig(
        name="tiny-hnet-v2",
        vocab_size=BYTE_VOCAB_SIZE,
        max_seq_len=128,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        d_core=64,
        n_core_heads=4,
        n_core_kv_heads=2,
        d_core_ff=128,
        n_enc=1,
        n_core=2,
        n_loops=2,
        n_dec=1,
        window_size=32,
        conv_kernel=4,
        chunk_bucket=8,
        target_ratio=4.5,
        ratio_loss_weight=0.05,
    )
    model = CoreGradByteLM(cfg)
    x = torch.randint(32, 122, (2, 48))
    y = torch.randint(32, 122, (2, 48))

    model.eval()
    x_mod = x.clone()
    x_mod[:, 24:] = (x_mod[:, 24:] + 17) % 256
    with torch.no_grad():
        la, _ = model(x)
        lb, _ = model(x_mod)
    assert float((la[:, :24] - lb[:, :24]).abs().max().item()) < 1e-5

    model.train()
    _, loss, _ = model(x, y, return_aux=True)  # type: ignore[misc]
    assert loss is not None and torch.isfinite(loss)
    loss.backward()
    for pname in (
        "enc_blocks.0.local_conv.weight",
        "router.q_proj.weight",
        "core_in_proj.weight",
        "core_blocks.0.attn.q_proj.weight",
        "core_out_proj.weight",
        "dec_blocks.0.local_conv.weight",
    ):
        p = dict(model.named_parameters())[pname]
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on {pname}"


def test_hnet_entropy_adaptive_ratio_loss() -> None:
    torch.manual_seed(321)
    cfg = HNetConfig(
        name="tiny-hnet-entropy",
        vocab_size=BYTE_VOCAB_SIZE,
        max_seq_len=128,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        n_enc=1,
        n_core=2,
        n_loops=2,
        n_dec=1,
        window_size=32,
        conv_kernel=4,
        target_ratio=4.5,
        target_bits_per_chunk=4.8,
        min_target_ratio=2.5,
        max_target_ratio=10.0,
        ratio_loss_weight=0.03,
    )
    model = CoreGradByteLM(cfg)
    x = torch.randint(32, 122, (2, 48))
    y = torch.randint(32, 122, (2, 48))

    # Eval returns pure CE loss without ratio_loss term
    model.eval()
    with torch.no_grad():
        _, loss_eval, aux_eval = model(x, y, return_aux=True)  # type: ignore[misc]
    assert loss_eval is not None and abs(float(loss_eval.item()) - aux_eval["ce_loss"]) < 1e-5

    # Training runs per-sequence adaptive ratio loss with clean gradients to router
    model.train()
    _, loss_tr, aux_tr = model(x, y, return_aux=True)  # type: ignore[misc]
    assert loss_tr is not None and torch.isfinite(loss_tr)
    assert aux_tr["ratio_loss"] >= 0.0
    loss_tr.backward()
    for pname in ("router.q_proj.weight", "router.k_proj.weight", "router.bias"):
        p = dict(model.named_parameters())[pname]
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on {pname}"


def test_hnet_two_stage_hierarchical_strict_causality_and_grads() -> None:
    torch.manual_seed(777)
    cfg = HNetConfig(
        name="tiny-hnet-2stage",
        vocab_size=BYTE_VOCAB_SIZE,
        max_seq_len=128,
        d_model=32,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        n_stages=2,
        n_enc=1,
        n_mid_enc=1,
        n_core=2,
        n_loops=2,
        n_mid_dec=1,
        n_dec=1,
        window_size=32,
        conv_kernel=4,
        chunk_bucket=8,
        target_ratio=2.5,
        stage1_target_ratio=2.5,
        ratio_loss_weight=0.03,
    )
    model = CoreGradByteLM(cfg)
    x = torch.randint(32, 122, (2, 64))
    y = torch.randint(32, 122, (2, 64))

    # Strict bit-for-bit causality across BOTH hierarchical routers
    model.eval()
    x_mod = x.clone()
    x_mod[:, 32:] = (x_mod[:, 32:] + 19) % 256
    with torch.no_grad():
        la, _ = model(x)
        lb, _ = model(x_mod)
    max_diff = float((la[:, :32] - lb[:, :32]).abs().max().item())
    assert max_diff < 1e-5, f"2-stage causality leak detected: max diff={max_diff}"

    # Verify both routers are assigned to AdamW (NOT Muon)
    opt = build_optimizer(model, optimizer_type="muon", lr=8e-4, muon_lr=0.015, weight_decay=0.05)
    muon_ids = {id(p) for pg in opt.optimizers[0].param_groups for p in pg["params"]}
    for pname, p in model.named_parameters():
        if "router" in pname:
            assert id(p) not in muon_ids, f"Router param {pname} should use AdamW, not Muon"

    # Full backward pass flows gradients into both routers and mid blocks
    model.train()
    _, loss, aux = model(x, y, return_aux=True)  # type: ignore[misc]
    assert loss is not None and torch.isfinite(loss)
    assert aux["stage0_ratio"] >= 1.0 and aux["stage1_ratio"] >= 1.0
    loss.backward()
    for pname in (
        "enc_blocks.0.local_conv.weight",
        "router.q_proj.weight",
        "mid_enc_blocks.0.attn.q_proj.weight",
        "router_1.q_proj.weight",
        "core_blocks.0.attn.q_proj.weight",
        "res_proj_1.weight",
        "mid_dec_blocks.0.attn.q_proj.weight",
        "dec_blocks.0.local_conv.weight",
    ):
        p = dict(model.named_parameters())[pname]
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, f"Zero grad on {pname}"

    # Chunk inspection round-trips exact input string
    tok = ByteTokenizer()
    chunks = model.inspect_chunks("Gallia est omnis divisa.", tok, device=torch.device("cpu"))
    assert "".join(chunks) == "Gallia est omnis divisa."
