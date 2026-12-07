"""Clean, modern decoder-only Transformer for coregrad.

Features:
- Pre-RMSNorm + optional QK-Norm for training stability
- Rotary Position Embeddings (RoPE)
- Grouped-Query Attention (GQA) via PyTorch Flash SDPA
- SwiGLU MLP (bias-free linear layers)
- Tied input/output embeddings
- Optional activation checkpointing for tight VRAM budgets
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from pyrenoia.config import load_yaml


@dataclass
class ModelConfig:
    name: str = "coregrad-125m"
    vocab_size: int = 16384
    max_seq_len: int = 2048
    n_layer: int = 16
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    d_ff: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    qk_norm: bool = True
    tie_embeddings: bool = True
    activation_checkpointing: bool = False
    n_loops: int = 1
    loop_start: int = 0
    loop_end: int | None = None
    loop_step_embed: bool = False
    loop_mode: str = "add"  # "add" | "rms_add" | "gru" | "nested_gru"
    inner_loops: int = 1
    inner_split: int | None = None
    mtp_heads: int = 0
    mtp_loss_weight: float = 0.2
    latent_align_dim: int = 0

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.n_loops < 1:
            raise ValueError(f"n_loops must be >= 1, got {self.n_loops}")
        if self.loop_mode not in ("add", "rms_add", "gru", "nested_gru"):
            raise ValueError(f"Unsupported loop_mode: {self.loop_mode!r}")
        end = self.n_layer if self.loop_end is None else self.loop_end
        if not (0 <= self.loop_start < end <= self.n_layer):
            raise ValueError(
                f"Invalid loop slice [{self.loop_start}:{end}] for n_layer={self.n_layer}"
            )
        if self.loop_mode == "nested_gru" and self.n_loops > 1:
            core = end - self.loop_start
            if self.inner_loops < 1:
                raise ValueError(f"inner_loops must be >= 1, got {self.inner_loops}")
            if core < 2:
                raise ValueError(f"nested_gru requires core >= 2 layers, got {core}")
            split = core // 2 if self.inner_split is None else self.inner_split
            if not (1 <= split < core):
                raise ValueError(
                    f"Invalid inner_split={split} for core={core} (must be in [1, {core - 1}])"
                )

    @property
    def resolved_loop_end(self) -> int:
        return self.n_layer if self.loop_end is None else self.loop_end

    @property
    def resolved_inner_split(self) -> int:
        core = self.resolved_loop_end - self.loop_start
        return core // 2 if self.inner_split is None else self.inner_split

    @property
    def effective_layers(self) -> int:
        end = self.resolved_loop_end
        core = end - self.loop_start
        if self.loop_mode == "nested_gru" and self.n_loops > 1:
            fast_n = self.resolved_inner_split
            slow_n = core - fast_n
            return self.loop_start + self.n_loops * (self.inner_loops * fast_n + slow_n) + (self.n_layer - end)
        return self.loop_start + self.n_loops * core + (self.n_layer - end)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def from_yaml(cls, path: Path | str, **overrides: Any) -> ModelConfig:
        data = load_yaml(Path(path))
        data.update(overrides)
        return cls(**data)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    if head_dim % 2 != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, head_dim // 2)
    cos = freqs.cos()[None, None, :, :]  # (1, 1, T, head_dim // 2)
    sin = freqs.sin()[None, None, :, :]
    return cos, sin


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to x of shape (B, H, T, D)."""
    x_dtype = x.dtype
    x1 = x[..., 0::2].float()
    x2 = x[..., 1::2].float()
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2).to(x_dtype)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.use_gqa = self.n_kv_heads != self.n_heads

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.use_gqa)
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class PyrenoiaLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.use_gru_loop = cfg.n_loops > 1 and cfg.loop_mode == "gru"
        self.use_nested_gru_loop = cfg.n_loops > 1 and cfg.loop_mode == "nested_gru"
        n_loop_embs = cfg.n_loops * cfg.inner_loops if self.use_nested_gru_loop else cfg.n_loops
        self.loop_emb: nn.Parameter | None = (
            nn.Parameter(torch.zeros(n_loop_embs, cfg.d_model))
            if (cfg.n_loops > 1 and cfg.loop_step_embed)
            else None
        )
        self.outer_loop_emb: nn.Parameter | None = (
            nn.Parameter(torch.zeros(cfg.n_loops, cfg.d_model))
            if (self.use_nested_gru_loop and cfg.loop_step_embed)
            else None
        )
        if self.use_gru_loop:
            self.loop_e0_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.loop_s_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.loop_in_proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
            self.loop_gate_proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=True)
        elif self.use_nested_gru_loop:
            self.loop_e0_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.loop_fast_s_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.loop_fast_h_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.loop_fast_in_proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
            self.loop_fast_gate_proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=True)
            self.loop_slow_s_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.loop_slow_l_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.loop_slow_in_proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
            self.loop_slow_gate_proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=True)

        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.mtp_heads: nn.ModuleList | None = (
            nn.ModuleList(
                [
                    nn.Sequential(
                        RMSNorm(cfg.d_model, eps=cfg.norm_eps),
                        nn.Linear(cfg.d_model, cfg.d_model, bias=False),
                        nn.SiLU(),
                        nn.Linear(cfg.d_model, cfg.d_model, bias=False),
                    )
                    for _ in range(cfg.mtp_heads)
                ]
            )
            if cfg.mtp_heads > 0
            else None
        )
        self.latent_align_norm: RMSNorm | None = (
            RMSNorm(cfg.d_model, eps=cfg.norm_eps) if cfg.latent_align_dim > 0 else None
        )
        self.latent_align_proj: nn.Linear | None = (
            nn.Linear(cfg.d_model, cfg.latent_align_dim, bias=False) if cfg.latent_align_dim > 0 else None
        )

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        if self.use_gru_loop:
            # Start gate moderately open (~0.62) so depth passes learn cleanly from step 0
            nn.init.constant_(self.loop_gate_proj.bias, 0.5)
            nn.init.normal_(self.loop_in_proj.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * cfg.n_loops))
        elif self.use_nested_gru_loop:
            nn.init.constant_(self.loop_fast_gate_proj.bias, 0.5)
            nn.init.constant_(self.loop_slow_gate_proj.bias, 0.5)
            nn.init.normal_(
                self.loop_fast_in_proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2.0 * cfg.n_loops * cfg.inner_loops),
            )
            nn.init.normal_(
                self.loop_slow_in_proj.weight,
                mean=0.0,
                std=0.02 / math.sqrt(2.0 * cfg.n_loops),
            )
        # Scale residual output projections by effective execution depth
        residual_std = 0.02 / math.sqrt(2.0 * cfg.effective_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        # Deduplicate by Parameter object identity (works on meta device too).
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def iter_execution_steps(self) -> list[tuple[int | None, TransformerBlock]]:
        """Return ordered (loop_emb_idx_or_none, block) steps matching forward() execution.

        loop_emb_idx is non-None only on the first block of each recurrent iteration when
        loop_step_embed is active.
        """
        if self.cfg.n_loops == 1:
            return [(None, block) for block in self.blocks]
        start = self.cfg.loop_start
        end = self.cfg.resolved_loop_end
        steps: list[tuple[int | None, TransformerBlock]] = [(None, self.blocks[i]) for i in range(start)]
        if self.use_nested_gru_loop:
            mid = start + self.cfg.resolved_inner_split
            for outer_idx in range(self.cfg.n_loops):
                for inner_idx in range(self.cfg.inner_loops):
                    for offset, i in enumerate(range(start, mid)):
                        emb_idx = (
                            outer_idx * self.cfg.inner_loops + inner_idx
                            if (offset == 0 and self.loop_emb is not None)
                            else None
                        )
                        steps.append((emb_idx, self.blocks[i]))
                for i in range(mid, end):
                    steps.append((None, self.blocks[i]))
        else:
            for loop_idx in range(self.cfg.n_loops):
                for offset, i in enumerate(range(start, end)):
                    emb_idx = loop_idx if (offset == 0 and self.loop_emb is not None) else None
                    steps.append((emb_idx, self.blocks[i]))
        for i in range(end, self.cfg.n_layer):
            steps.append((None, self.blocks[i]))
        return steps

    def _run_block(
        self, block: TransformerBlock, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        if self.cfg.activation_checkpointing and self.training:
            return checkpoint(block, x, cos, sin, use_reentrant=False)
        return block(x, cos, sin)

    def _forward_to_core(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run token embedding, prelude, and recurrent core (stopping before coda layers)."""
        _, seq_len = idx.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.cfg.max_seq_len}")

        x = self.tok_emb(idx)
        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]

        if self.cfg.n_loops == 1:
            for block in self.blocks:
                x = self._run_block(block, x, cos, sin)
            return x, cos, sin

        start = self.cfg.loop_start
        end = self.cfg.resolved_loop_end
        for i in range(start):
            x = self._run_block(self.blocks[i], x, cos, sin)
        if self.use_gru_loop:
            e0 = self.loop_e0_norm(x)
            for loop_idx in range(self.cfg.n_loops):
                s_norm = self.loop_s_norm(x)
                cat_in = torch.cat((s_norm, e0), dim=-1)
                z = torch.sigmoid(self.loop_gate_proj(cat_in))
                h = s_norm + self.loop_in_proj(F.silu(cat_in))
                if self.loop_emb is not None:
                    h = h + self.loop_emb[loop_idx]
                for i in range(start, end):
                    h = self._run_block(self.blocks[i], h, cos, sin)
                x = (1.0 - z) * x + z * h
        elif self.use_nested_gru_loop:
            mid = start + self.cfg.resolved_inner_split
            e0 = self.loop_e0_norm(x)
            h_high = x
            h_low = x
            for outer_idx in range(self.cfg.n_loops):
                for inner_idx in range(self.cfg.inner_loops):
                    s_low = self.loop_fast_s_norm(h_low)
                    cond_low = self.loop_fast_h_norm(h_high) + e0
                    cat_low = torch.cat((s_low, cond_low), dim=-1)
                    z_low = torch.sigmoid(self.loop_fast_gate_proj(cat_low))
                    cand_low = s_low + self.loop_fast_in_proj(F.silu(cat_low))
                    if self.loop_emb is not None:
                        cand_low = cand_low + self.loop_emb[outer_idx * self.cfg.inner_loops + inner_idx]
                    for i in range(start, mid):
                        cand_low = self._run_block(self.blocks[i], cand_low, cos, sin)
                    h_low = (1.0 - z_low) * h_low + z_low * cand_low
                s_high = self.loop_slow_s_norm(h_high)
                s_low_out = self.loop_slow_l_norm(h_low)
                cat_high = torch.cat((s_high, s_low_out), dim=-1)
                z_high = torch.sigmoid(self.loop_slow_gate_proj(cat_high))
                cand_high = s_high + self.loop_slow_in_proj(F.silu(cat_high))
                if self.outer_loop_emb is not None:
                    cand_high = cand_high + self.outer_loop_emb[outer_idx]
                for i in range(mid, end):
                    cand_high = self._run_block(self.blocks[i], cand_high, cos, sin)
                h_high = (1.0 - z_high) * h_high + z_high * cand_high
            x = h_high
        else:
            for loop_idx in range(self.cfg.n_loops):
                if self.loop_emb is not None:
                    if self.cfg.loop_mode == "rms_add":
                        x_rms = x.detach().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-3)
                        x = x + self.loop_emb[loop_idx] * x_rms
                    else:
                        x = x + self.loop_emb[loop_idx]
                for i in range(start, end):
                    x = self._run_block(self.blocks[i], x, cos, sin)
        return x, cos, sin

    def forward_latent_align(
        self, idx: torch.Tensor, lengths: torch.Tensor, target_embs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Align post-core final-token hidden state against frozen semantic teacher embeddings."""
        if self.latent_align_norm is None or self.latent_align_proj is None:
            raise ValueError("forward_latent_align requires latent_align_dim > 0")
        h_core, _, _ = self._forward_to_core(idx)
        batch_idx = torch.arange(idx.size(0), device=idx.device)
        last_idx = (lengths - 1).clamp(0, idx.size(1) - 1)
        h_last = h_core[batch_idx, last_idx]
        pred = F.normalize(self.latent_align_proj(self.latent_align_norm(h_last)).float(), dim=-1)
        tgt = F.normalize(target_embs.float(), dim=-1)
        cos_sim = (pred * tgt).sum(dim=-1).mean()
        return 1.0 - cos_sim, cos_sim.detach()

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        x, cos, sin = self._forward_to_core(idx)
        if self.cfg.n_loops > 1:
            for i in range(self.cfg.resolved_loop_end, self.cfg.n_layer):
                x = self._run_block(self.blocks[i], x, cos, sin)

        x_pre_norm = x
        x = self.final_norm(x_pre_norm)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
            )
            if self.training and self.mtp_heads is not None:
                seq_len = idx.size(1)
                mtp_losses: list[torch.Tensor] = []
                for offset, head in enumerate(self.mtp_heads, start=1):
                    if seq_len <= offset:
                        break
                    h_k = x_pre_norm[:, :-offset, :] + head(x_pre_norm[:, :-offset, :])
                    logits_k = self.lm_head(self.final_norm(h_k))
                    mtp_losses.append(
                        F.cross_entropy(
                            logits_k.reshape(-1, logits_k.size(-1)),
                            targets[:, offset:].reshape(-1),
                            ignore_index=-100,
                        )
                    )
                if mtp_losses:
                    loss = loss + self.cfg.mtp_loss_weight * (sum(mtp_losses) / len(mtp_losses))
        return logits, loss

    @torch.no_grad()
    def compute_health_vitals(self, idx: torch.Tensor) -> dict[str, float]:
        """Lightweight early-warning diagnostics for weight/activation scale and loop health."""
        was_training = self.training
        self.eval()
        max_w_rms = 0.0
        for name, p in self.named_parameters():
            if p.ndim >= 2 and "tok_emb" not in name and "lm_head" not in name:
                rms = float(p.detach().float().pow(2).mean().sqrt().item())
                max_w_rms = max(max_w_rms, rms)

        _, seq_len = idx.shape
        x = self.tok_emb(idx)
        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]

        loop_cos: float | None = None
        loop_gate_mean: float | None = None
        fast_loop_cos: float | None = None
        fast_gate_mean: float | None = None
        slow_gate_mean: float | None = None
        if self.cfg.n_loops == 1:
            for block in self.blocks:
                x = block(x, cos, sin)
        else:
            start = self.cfg.loop_start
            end = self.cfg.resolved_loop_end
            for i in range(start):
                x = self.blocks[i](x, cos, sin)
            prev = x.float()
            gate_vals: list[float] = []
            if self.use_gru_loop:
                e0 = self.loop_e0_norm(x)
                for loop_idx in range(self.cfg.n_loops):
                    s_norm = self.loop_s_norm(x)
                    cat_in = torch.cat((s_norm, e0), dim=-1)
                    z = torch.sigmoid(self.loop_gate_proj(cat_in))
                    gate_vals.append(float(z.float().mean().item()))
                    h = s_norm + self.loop_in_proj(F.silu(cat_in))
                    if self.loop_emb is not None:
                        h = h + self.loop_emb[loop_idx]
                    for i in range(start, end):
                        h = self.blocks[i](h, cos, sin)
                    x = (1.0 - z) * x + z * h
                    cur = x.float()
                    loop_cos = float(F.cosine_similarity(prev, cur, dim=-1).mean().item())
                    prev = cur
                loop_gate_mean = sum(gate_vals) / max(len(gate_vals), 1)
            elif self.use_nested_gru_loop:
                mid = start + self.cfg.resolved_inner_split
                e0 = self.loop_e0_norm(x)
                h_high = x
                h_low = x
                fast_gates: list[float] = []
                slow_gates: list[float] = []
                prev_low = h_low.float()
                for outer_idx in range(self.cfg.n_loops):
                    for inner_idx in range(self.cfg.inner_loops):
                        s_low = self.loop_fast_s_norm(h_low)
                        cond_low = self.loop_fast_h_norm(h_high) + e0
                        cat_low = torch.cat((s_low, cond_low), dim=-1)
                        z_low = torch.sigmoid(self.loop_fast_gate_proj(cat_low))
                        fast_gates.append(float(z_low.float().mean().item()))
                        cand_low = s_low + self.loop_fast_in_proj(F.silu(cat_low))
                        if self.loop_emb is not None:
                            cand_low = cand_low + self.loop_emb[outer_idx * self.cfg.inner_loops + inner_idx]
                        for i in range(start, mid):
                            cand_low = self.blocks[i](cand_low, cos, sin)
                        h_low = (1.0 - z_low) * h_low + z_low * cand_low
                        cur_low = h_low.float()
                        fast_loop_cos = float(F.cosine_similarity(prev_low, cur_low, dim=-1).mean().item())
                        prev_low = cur_low
                    s_high = self.loop_slow_s_norm(h_high)
                    s_low_out = self.loop_slow_l_norm(h_low)
                    cat_high = torch.cat((s_high, s_low_out), dim=-1)
                    z_high = torch.sigmoid(self.loop_slow_gate_proj(cat_high))
                    slow_gates.append(float(z_high.float().mean().item()))
                    cand_high = s_high + self.loop_slow_in_proj(F.silu(cat_high))
                    if self.outer_loop_emb is not None:
                        cand_high = cand_high + self.outer_loop_emb[outer_idx]
                    for i in range(mid, end):
                        cand_high = self.blocks[i](cand_high, cos, sin)
                    h_high = (1.0 - z_high) * h_high + z_high * cand_high
                    cur = h_high.float()
                    loop_cos = float(F.cosine_similarity(prev, cur, dim=-1).mean().item())
                    prev = cur
                x = h_high
                fast_gate_mean = sum(fast_gates) / max(len(fast_gates), 1)
                slow_gate_mean = sum(slow_gates) / max(len(slow_gates), 1)
                loop_gate_mean = 0.5 * (fast_gate_mean + slow_gate_mean)
            else:
                for loop_idx in range(self.cfg.n_loops):
                    if self.loop_emb is not None:
                        if self.cfg.loop_mode == "rms_add":
                            x_rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-3)
                            x = x + self.loop_emb[loop_idx] * x_rms
                        else:
                            x = x + self.loop_emb[loop_idx]
                    for i in range(start, end):
                        x = self.blocks[i](x, cos, sin)
                    cur = x.float()
                    loop_cos = float(F.cosine_similarity(prev, cur, dim=-1).mean().item())
                    prev = cur
            for i in range(end, self.cfg.n_layer):
                x = self.blocks[i](x, cos, sin)

        act_rms = float(x.float().pow(2).mean().sqrt().item())
        logits = self.lm_head(self.final_norm(x)).float()
        max_logit = float(logits.abs().max().item())

        if was_training:
            self.train()
        out: dict[str, float] = {
            "max_w_rms": round(max_w_rms, 5),
            "act_rms": round(act_rms, 3),
            "max_logit": round(max_logit, 2),
        }
        if loop_cos is not None:
            out["loop_cos"] = round(loop_cos, 4)
        if loop_gate_mean is not None:
            out["loop_gate_mean"] = round(loop_gate_mean, 4)
        if fast_loop_cos is not None:
            out["fast_loop_cos"] = round(fast_loop_cos, 4)
        if fast_gate_mean is not None:
            out["fast_gate_mean"] = round(fast_gate_mean, 4)
        if slow_gate_mean is not None:
            out["slow_gate_mean"] = round(slow_gate_mean, 4)
        return out

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 50,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.max_seq_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if temperature <= 0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_tok), dim=1)
            if eos_token_id is not None and (next_tok == eos_token_id).all():
                break
        return idx
