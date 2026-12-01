"""pyrenoia-Byte: H-Net End-to-End Dynamic UTF-8 Patching + Outer-GRU Looped Cognitive Core.

Architecture (strictly causal at both byte and chunk resolution):
  1. Raw UTF-8 + special-token embedding (vocab=288 -> ~0.15M params, zero BPE lock-in)
  2. Local Byte Encoder: n_enc causal sliding-window Transformer blocks (window_size=256)
  3. H-Net Cosine-Similarity Boundary Router:
       p_t = 0.5 * (1 - cos(q_t, k_{t-1})), p_0 = 1.0, b_t = (p_t >= 0.5)
       Ratio load-balancing loss guides mean compression toward target_ratio (~4.5 bytes/chunk)
  4. Downsampling -> Global n_core x n_loops Outer-GRU Depth-RNN Core at chunk resolution
     (valid chunks sit contiguously on the left, so standard causal Flash SDPA is exact!)
  5. Chunk-level parallel O(log M) causal EMA smoothing + Straight-Through Estimator (STE)
     confidence-gated upsampling + residual skip from byte encoder
  6. Local Byte Decoder: n_dec causal sliding-window Transformer blocks -> 288-way head
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

_COMPILED_FLEX_ATTN: Any = None


def _get_compiled_flex_attn() -> Any:
    global _COMPILED_FLEX_ATTN
    if _COMPILED_FLEX_ATTN is None:
        _COMPILED_FLEX_ATTN = torch.compile(flex_attention)
    return _COMPILED_FLEX_ATTN

from pyrenoia.config import load_yaml
from pyrenoia.model.transformer import (
    ModelConfig,
    RMSNorm,
    SwiGLU,
    TransformerBlock,
    apply_rotary_emb,
    precompute_rope_freqs,
)
from pyrenoia.tokenizer.byte_tok import BYTE_VOCAB_SIZE


@dataclass
class HNetConfig:
    name: str = "coregrad-32m-hnet-gru"
    vocab_size: int = BYTE_VOCAB_SIZE
    max_seq_len: int = 8192
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 4
    d_ff: int = 1408
    # Optional asymmetric wider global core (d_core > d_model, as in H-Net); None -> uniform d_model
    d_core: int | None = None
    n_core_heads: int | None = None
    n_core_kv_heads: int | None = None
    d_core_ff: int | None = None
    n_enc: int = 2
    n_core: int = 4
    n_loops: int = 3
    n_dec: int = 2
    # Optional 2-stage hierarchical H-Net (Hwang et al. 2025): byte -> mid sub-chunks -> core chunks
    n_stages: int = 1
    n_mid_enc: int = 0
    n_mid_dec: int = 0
    stage1_target_ratio: float = 2.5
    window_size: int = 256
    conv_kernel: int = 0  # Optional causal depthwise Conv1d(k) inside local byte enc/dec blocks (0 = off)
    chunk_bucket: int = 1  # Pad chunk length M to multiple of chunk_bucket for torch.compile stability
    target_ratio: float = 4.5
    # Optional entropy-adaptive ratio target (>0 enables per-sequence target_N = clamp(target_bits/bpb, min, max))
    target_bits_per_chunk: float = 0.0
    min_target_ratio: float = 2.5
    max_target_ratio: float = 10.0
    ratio_loss_weight: float = 0.03
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    qk_norm: bool = True
    tie_embeddings: bool = True
    loop_step_embed: bool = True
    loop_mode: str = "gru"

    def __post_init__(self) -> None:
        self.target_ratio = float(self.target_ratio)
        self.stage1_target_ratio = float(self.stage1_target_ratio)
        self.target_bits_per_chunk = float(self.target_bits_per_chunk)
        self.min_target_ratio = float(self.min_target_ratio)
        self.max_target_ratio = float(self.max_target_ratio)
        self.ratio_loss_weight = float(self.ratio_loss_weight)
        self.rope_theta = float(self.rope_theta)
        self.norm_eps = float(self.norm_eps)
        if self.n_stages not in (1, 2):
            raise ValueError(f"n_stages must be 1 or 2, got {self.n_stages}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")
        if self.resolved_d_core % self.resolved_n_core_heads != 0:
            raise ValueError(
                f"d_core ({self.resolved_d_core}) must be divisible by n_core_heads ({self.resolved_n_core_heads})"
            )
        if self.resolved_n_core_heads % self.resolved_n_core_kv_heads != 0:
            raise ValueError("n_core_heads must be divisible by n_core_kv_heads")
        if self.target_ratio <= 1.0:
            raise ValueError(f"target_ratio must be > 1.0, got {self.target_ratio}")

    @property
    def resolved_d_core(self) -> int:
        return self.d_model if self.d_core is None else self.d_core

    @property
    def resolved_n_core_heads(self) -> int:
        return self.n_heads if self.n_core_heads is None else self.n_core_heads

    @property
    def resolved_n_core_kv_heads(self) -> int:
        return self.n_kv_heads if self.n_core_kv_heads is None else self.n_core_kv_heads

    @property
    def resolved_d_core_ff(self) -> int:
        return self.d_ff if self.d_core_ff is None else self.d_core_ff

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def core_head_dim(self) -> int:
        return self.resolved_d_core // self.resolved_n_core_heads

    @property
    def effective_layers(self) -> int:
        return self.n_enc + self.n_mid_enc + self.n_core * self.n_loops + self.n_mid_dec + self.n_dec

    def to_block_cfg(self) -> ModelConfig:
        return ModelConfig(
            name=self.name,
            vocab_size=self.vocab_size,
            max_seq_len=self.max_seq_len,
            n_layer=1,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            d_ff=self.d_ff,
            rope_theta=self.rope_theta,
            norm_eps=self.norm_eps,
            qk_norm=self.qk_norm,
            tie_embeddings=self.tie_embeddings,
        )

    def to_core_block_cfg(self) -> ModelConfig:
        return ModelConfig(
            name=self.name,
            vocab_size=self.vocab_size,
            max_seq_len=self.max_seq_len,
            n_layer=1,
            d_model=self.resolved_d_core,
            n_heads=self.resolved_n_core_heads,
            n_kv_heads=self.resolved_n_core_kv_heads,
            d_ff=self.resolved_d_core_ff,
            rope_theta=self.rope_theta,
            norm_eps=self.norm_eps,
            qk_norm=self.qk_norm,
            tie_embeddings=self.tie_embeddings,
        )

    @classmethod
    def from_yaml(cls, path: Path | str, **overrides: Any) -> HNetConfig:
        data = load_yaml(Path(path))
        data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**data)


class SlidingWindowAttention(nn.Module):
    """Strictly causal local sliding-window GQA using flex_attention on CUDA and masked SDPA on CPU."""

    def __init__(self, cfg: HNetConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.window_size = cfg.window_size
        self.use_gqa = self.n_kv_heads != self.n_heads

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        self.qk_norm = cfg.qk_norm
        if cfg.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=cfg.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_mask: Any = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        if seq_len <= self.window_size:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=self.use_gqa)
        elif block_mask is not None and x.is_cuda:
            y = _get_compiled_flex_attn()(q, k, v, block_mask=block_mask, enable_gqa=self.use_gqa)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, enable_gqa=self.use_gqa)

        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(y)


class LocalByteBlock(nn.Module):
    """Pre-RMSNorm sliding-window causal Transformer block with optional causal depthwise Conv1d(k)."""

    def __init__(self, cfg: HNetConfig) -> None:
        super().__init__()
        block_cfg = cfg.to_block_cfg()
        self.conv_kernel = cfg.conv_kernel
        if cfg.conv_kernel > 1:
            self.conv_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
            self.local_conv = nn.Conv1d(
                cfg.d_model, cfg.d_model, kernel_size=cfg.conv_kernel, groups=cfg.d_model, bias=False
            )
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = SlidingWindowAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLU(block_cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_mask: Any = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.conv_kernel > 1:
            # Strictly causal left-padded depthwise 1D convolution over raw UTF-8 n-grams
            c_in = self.conv_norm(x).transpose(1, 2)
            c_in = F.pad(c_in, (self.conv_kernel - 1, 0))
            x = x + F.silu(self.local_conv(c_in).transpose(1, 2))
        x = x + self.attn(self.attn_norm(x), cos, sin, block_mask=block_mask, attn_mask=attn_mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class HNetRouter(nn.Module):
    """End-to-end differentiable cosine-similarity boundary router (Hwang, Wang & Gu, 2025)."""

    def __init__(self, d_model: int, target_ratio: float = 4.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.target_ratio = target_ratio
        self.eps = eps
        # LayerNorm (zero-mean) prevents shared DC drift across channels from collapsing cos_sim -> +1
        self.norm = nn.LayerNorm(d_model, eps=eps)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        # Learnable threshold shift lets ratio loss center R ~ target_ratio smoothly
        self.bias = nn.Parameter(torch.zeros(()))
        # Initialize close to identity so initial cosine similarity is meaningful and well-conditioned
        nn.init.eye_(self.q_proj.weight)
        nn.init.eye_(self.k_proj.weight)

    @staticmethod
    def compute_ratio_loss(
        p: torch.Tensor,
        b: torch.Tensor,
        target_ratio: float | torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute H-Net ratio load-balancing loss (supports scalar or per-sequence target_ratio (B,))."""
        seq_len = p.size(1)
        if seq_len <= 1:
            return torch.zeros((), device=p.device, dtype=torch.float32)

        b_rest = b[:, 1:].float()
        p_rest = p[:, 1:]
        if valid_mask is not None:
            vm = valid_mask[:, 1:].float()
            denom = vm.sum(dim=1).clamp(min=1.0)
            f_seq = (b_rest * vm).sum(dim=1).detach() / denom
            g_seq = (p_rest * vm).sum(dim=1) / denom
            active = (vm.sum(dim=1) > 0).float()
        else:
            f_seq = b_rest.mean(dim=1).detach()
            g_seq = p_rest.mean(dim=1)
            active = torch.ones_like(f_seq)

        n = target_ratio if isinstance(target_ratio, torch.Tensor) else torch.full_like(f_seq, float(target_ratio))
        n = n.to(dtype=torch.float32, device=p.device).clamp(min=1.05)
        loss_seq = (n / (n - 1.0)) * ((n - 1.0) * f_seq * g_seq + (1.0 - f_seq) * (1.0 - g_seq))
        return (loss_seq * active).sum() / active.sum().clamp(min=1.0)

    def forward(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        target_ratio: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (boundary_probs (B, L), boundary_mask (B, L) bool, ratio_loss scalar)."""
        bsz, _seq_len, _ = h.shape
        hn = self.norm(h).float()
        q = F.normalize(self.q_proj(hn), dim=-1, eps=self.eps)
        k = F.normalize(self.k_proj(hn), dim=-1, eps=self.eps)

        # Strictly causal: p_t = 0.5 * (1 - cos(q_t, k_{t-1}) + bias), forced p_0 = 1.0
        cos_sim = (q[:, 1:, :] * k[:, :-1, :]).sum(dim=-1)
        p_rest = (0.5 * (1.0 - cos_sim + self.bias)).clamp(1e-5, 1.0 - 1e-5)
        p0 = torch.ones((bsz, 1), device=h.device, dtype=torch.float32)
        p = torch.cat([p0, p_rest], dim=1)  # (B, L)

        b = p >= 0.5
        if valid_mask is not None:
            b = b & valid_mask
            b[:, 0] = True
        n_eff = self.target_ratio if target_ratio is None else target_ratio
        ratio_loss = self.compute_ratio_loss(p, b, n_eff, valid_mask=valid_mask)
        return p, b, ratio_loss


def parallel_ema_scan(z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Exact causal EMA smoothing z_tilde[m] = p[m]*z[m] + (1-p[m])*z_tilde[m-1] in O(log M) GPU ops.

    Args:
        z: Chunk latent sequence of shape (B, M, D).
        p: Boundary probabilities of shape (B, M) with p[:, 0] == 1.0.
    """
    m_len = z.size(1)
    if m_len <= 1:
        return z
    a = (1.0 - p.float()).unsqueeze(-1)  # (B, M, 1), a[:, 0] = 0
    u = p.float().unsqueeze(-1) * z.float()  # (B, M, D)
    stride = 1
    while stride < m_len:
        u_prev = u[:, :-stride]
        a_prev = a[:, :-stride]
        u_cur = u[:, stride:]
        a_cur = a[:, stride:]
        u = torch.cat([u[:, :stride], a_cur * u_prev + u_cur], dim=1)
        a = torch.cat([a[:, :stride], a_cur * a_prev], dim=1)
        stride *= 2
    return u.to(z.dtype)


class PyrenoiaByteLM(nn.Module):
    """H-Net End-to-End Dynamic UTF-8 Byte Language Model with Outer-GRU Looped Core."""

    def __init__(self, cfg: HNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        core_cfg = cfg.to_core_block_cfg()
        d_core = cfg.resolved_d_core
        self.is_asymmetric = d_core != cfg.d_model

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.enc_blocks = nn.ModuleList([LocalByteBlock(cfg) for _ in range(cfg.n_enc)])
        self.router = HNetRouter(cfg.d_model, target_ratio=cfg.target_ratio, eps=cfg.norm_eps)

        # Optional Stage-1 hierarchical chunking (byte -> mid sub-chunks -> global core chunks)
        self.mid_enc_blocks: nn.ModuleList | None = None
        self.mid_dec_blocks: nn.ModuleList | None = None
        self.router_1: HNetRouter | None = None
        self.res_proj_1: nn.Linear | None = None
        if cfg.n_stages == 2:
            mid_cfg = cfg.to_block_cfg()
            self.mid_enc_blocks = nn.ModuleList([TransformerBlock(mid_cfg) for _ in range(cfg.n_mid_enc)])
            self.router_1 = HNetRouter(cfg.d_model, target_ratio=cfg.stage1_target_ratio, eps=cfg.norm_eps)
            self.res_proj_1 = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.mid_dec_blocks = nn.ModuleList([TransformerBlock(mid_cfg) for _ in range(cfg.n_mid_dec)])

        # Optional asymmetric projection between local byte space (d_model) and global core (d_core)
        if self.is_asymmetric:
            self.core_in_proj = nn.Linear(cfg.d_model, d_core, bias=False)
            self.core_out_proj = nn.Linear(d_core, cfg.d_model, bias=False)

        # Global chunk-level Outer-GRU looped cognitive core (width d_core)
        self.core_blocks = nn.ModuleList([TransformerBlock(core_cfg) for _ in range(cfg.n_core)])
        self.loop_emb: nn.Parameter | None = (
            nn.Parameter(torch.zeros(cfg.n_loops, d_core))
            if (cfg.n_loops > 1 and cfg.loop_step_embed)
            else None
        )
        self.use_gru_loop = cfg.n_loops > 1 and cfg.loop_mode == "gru"
        if self.use_gru_loop:
            self.loop_e0_norm = RMSNorm(d_core, eps=cfg.norm_eps)
            self.loop_s_norm = RMSNorm(d_core, eps=cfg.norm_eps)
            self.loop_in_proj = nn.Linear(d_core * 2, d_core, bias=False)
            self.loop_gate_proj = nn.Linear(d_core * 2, d_core, bias=True)

        # Residual bridge from byte encoder around global core into byte decoder
        self.res_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dec_blocks = nn.ModuleList([LocalByteBlock(cfg) for _ in range(cfg.n_dec)])
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        if cfg.core_head_dim != cfg.head_dim:
            c_cos, c_sin = precompute_rope_freqs(cfg.core_head_dim, cfg.max_seq_len, cfg.rope_theta)
            self.register_buffer("core_rope_cos", c_cos, persistent=False)
            self.register_buffer("core_rope_sin", c_sin, persistent=False)
        else:
            self.register_buffer("core_rope_cos", cos, persistent=False)
            self.register_buffer("core_rope_sin", sin, persistent=False)
        self._block_mask_cache: dict[tuple[int, str], Any] = {}
        self._cpu_mask_cache: dict[int, torch.Tensor] = {}

        self._init_all_weights()

    def _init_all_weights(self) -> None:
        for name, module in self.named_modules():
            if name.startswith("router"):
                continue
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
        if self.use_gru_loop:
            nn.init.constant_(self.loop_gate_proj.bias, 0.5)
            nn.init.normal_(self.loop_in_proj.weight, mean=0.0, std=0.02 / math.sqrt(2.0 * self.cfg.n_loops))
        # Initialize residual skip slightly damped so global chunk latent carries primary signal
        nn.init.normal_(self.res_proj.weight, mean=0.0, std=0.02)
        if self.res_proj_1 is not None:
            nn.init.normal_(self.res_proj_1.weight, mean=0.0, std=0.02)
        residual_std = 0.02 / math.sqrt(2.0 * self.cfg.effective_layers)
        all_blocks: list[Any] = [*self.enc_blocks, *self.core_blocks, *self.dec_blocks]
        if self.mid_enc_blocks is not None:
            all_blocks.extend(self.mid_enc_blocks)
        if self.mid_dec_blocks is not None:
            all_blocks.extend(self.mid_dec_blocks)
        for block in all_blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.w_down.weight, mean=0.0, std=residual_std)
            if hasattr(block, "local_conv"):
                nn.init.normal_(block.local_conv.weight, mean=0.0, std=residual_std)

    def num_parameters(self, non_embedding: bool = False) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def _get_local_masks(self, seq_len: int, device: torch.device) -> tuple[Any, torch.Tensor | None]:
        if seq_len <= self.cfg.window_size:
            return None, None
        if device.type == "cuda":
            key = (seq_len, str(device))
            bm = self._block_mask_cache.get(key)
            if bm is None:
                win = self.cfg.window_size

                def sw_mask(_b: Any, _h: Any, q_idx: Any, kv_idx: Any) -> Any:
                    return (q_idx >= kv_idx) & (q_idx - kv_idx < win)

                bm = create_block_mask(sw_mask, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)
                self._block_mask_cache[key] = bm
            return bm, None
        cm = self._cpu_mask_cache.get(seq_len)
        if cm is None:
            idx = torch.arange(seq_len)
            diff = idx[:, None] - idx[None, :]
            cm = (diff >= 0) & (diff < self.cfg.window_size)
            self._cpu_mask_cache[seq_len] = cm
        return None, cm.to(device)

    def _run_global_core(self, z: torch.Tensor) -> tuple[torch.Tensor, float, float]:
        """Run n_core x n_loops Outer-GRU depth core over padded chunk tensor (B, M, D_core)."""
        m_len = z.size(1)
        cos = self.core_rope_cos[:, :, :m_len, :]
        sin = self.core_rope_sin[:, :, :m_len, :]

        e0_norm = self.loop_e0_norm(z) if self.use_gru_loop else None
        s = z
        loop_cos_val = 1.0
        gate_mean_val = 0.0
        prev_state: torch.Tensor | None = None

        for loop_idx in range(self.cfg.n_loops):
            if self.use_gru_loop:
                assert e0_norm is not None
                s_norm = self.loop_s_norm(s)
                cat = torch.cat([s_norm, e0_norm], dim=-1)
                h = s_norm + self.loop_in_proj(F.silu(cat))
                if self.loop_emb is not None:
                    h = h + self.loop_emb[loop_idx].to(h.dtype)
                for block in self.core_blocks:
                    h = block(h, cos, sin)
                gate = torch.sigmoid(self.loop_gate_proj(torch.cat([s_norm, self.loop_s_norm(h)], dim=-1)))
                s = (1.0 - gate) * s + gate * h
                if loop_idx == self.cfg.n_loops - 1:
                    gate_mean_val = float(gate.detach().float().mean().item())
            else:
                if self.loop_emb is not None:
                    s = s + self.loop_emb[loop_idx].to(s.dtype)
                for block in self.core_blocks:
                    s = block(s, cos, sin)
            if loop_idx == 1 and prev_state is not None:
                loop_cos_val = float(
                    F.cosine_similarity(
                        prev_state.detach().float().reshape(-1, s.size(-1)),
                        s.detach().float().reshape(-1, s.size(-1)),
                        dim=-1,
                    )
                    .mean()
                    .item()
                )
            if loop_idx == 0:
                prev_state = s.detach()
        return s, loop_cos_val, gate_mean_val

    def _downsample(
        self,
        h: torch.Tensor,
        p: torch.Tensor,
        b_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pack selected boundary vectors contiguously onto left side of (B, M, D)."""
        bsz, seq_len, d_dim = h.shape
        slot = b_mask.long().cumsum(dim=1) - 1  # (B, L) in [0, count_i - 1]
        counts = b_mask.long().sum(dim=1)  # (B,)
        max_chunks = max(1, int(counts.max().item()))
        if self.cfg.chunk_bucket > 1 and max_chunks < seq_len:
            bkt = self.cfg.chunk_bucket
            max_chunks = min(seq_len, ((max_chunks + bkt - 1) // bkt) * bkt)

        z_in = h.new_zeros((bsz, max_chunks, d_dim))
        p_sel = p.new_ones((bsz, max_chunks))
        batch_idx, pos_idx = b_mask.nonzero(as_tuple=True)
        slot_idx = slot[batch_idx, pos_idx]
        z_in[batch_idx, slot_idx] = h[batch_idx, pos_idx]
        p_sel[batch_idx, slot_idx] = p[batch_idx, pos_idx]
        return z_in, p_sel, slot, counts

    @staticmethod
    def _upsample(
        z_out: torch.Tensor,
        p_sel: torch.Tensor,
        slot: torch.Tensor,
        p: torch.Tensor,
        b_mask: torch.Tensor,
        h_skip: torch.Tensor,
    ) -> torch.Tensor:
        """Parallel O(log M) chunk EMA smoothing + STE confidence-gated upsampling + skip."""
        z_smooth = parallel_ema_scan(z_out, p_sel)  # (B, M, D)
        gather_idx = slot.unsqueeze(-1).expand(-1, -1, z_out.size(-1))
        z_up = torch.gather(z_smooth, dim=1, index=gather_idx)  # (B, L, D)
        conf = torch.where(b_mask, p, 1.0 - p)
        ste_gate = (1.0 + (conf - conf.detach())).to(z_up.dtype).unsqueeze(-1)
        return ste_gate * z_up + h_skip

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None] | tuple[torch.Tensor, torch.Tensor | None, dict[str, Any]]:
        bsz, seq_len = input_ids.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"seq_len {seq_len} exceeds max_seq_len {self.cfg.max_seq_len}")

        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]
        block_mask, attn_mask = self._get_local_masks(seq_len, input_ids.device)

        # 1. Local byte encoder
        h_enc = self.tok_emb(input_ids)
        for block in self.enc_blocks:
            h_enc = block(h_enc, cos, sin, block_mask=block_mask, attn_mask=attn_mask)

        # 2. Stage-0 cosine boundary router + downsampling
        p0, b0, ratio_loss_0 = self.router(h_enc)
        z0_in, p0_sel, slot0, counts0 = self._downsample(h_enc, p0, b0)

        # 3-4. Either 1-stage global core or 2-stage hierarchical chunking -> global core -> mid decoder
        ratio_loss = ratio_loss_0
        counts_top = counts0
        b_top_byte = b0
        stage0_ratio_val = float(seq_len) / max(float(counts0.float().mean().item()), 1.0)
        stage1_ratio_val = 1.0

        if self.cfg.n_stages == 2:
            assert self.mid_enc_blocks is not None
            assert self.mid_dec_blocks is not None
            assert self.router_1 is not None
            assert self.res_proj_1 is not None

            m0_len = z0_in.size(1)
            mid_cos = self.rope_cos[:, :, :m0_len, :]
            mid_sin = self.rope_sin[:, :, :m0_len, :]
            h_mid_enc = z0_in
            for block in self.mid_enc_blocks:
                h_mid_enc = block(h_mid_enc, mid_cos, mid_sin)

            valid_m0 = torch.arange(m0_len, device=h_enc.device).unsqueeze(0) < counts0.unsqueeze(1)
            p1, b1, ratio_loss_1 = self.router_1(h_mid_enc, valid_mask=valid_m0)
            z1_in, p1_sel, slot1, counts1 = self._downsample(h_mid_enc, p1, b1)

            z_core_in = self.core_in_proj(z1_in) if self.is_asymmetric else z1_in
            z_core_out, loop_cos_val, gate_mean_val = self._run_global_core(z_core_in)
            z1_out = self.core_out_proj(z_core_out) if self.is_asymmetric else z_core_out

            h_mid_dec = self._upsample(z1_out, p1_sel, slot1, p1, b1, self.res_proj_1(h_mid_enc))
            for block in self.mid_dec_blocks:
                h_mid_dec = block(h_mid_dec, mid_cos, mid_sin)
            z0_out = h_mid_dec

            ratio_loss = ratio_loss_0 + ratio_loss_1
            counts_top = counts1
            b_top_byte = b0 & torch.gather(b1, dim=1, index=slot0)
            stage1_ratio_val = float(counts0.float().mean().item()) / max(float(counts1.float().mean().item()), 1.0)
        else:
            z_core_in = self.core_in_proj(z0_in) if self.is_asymmetric else z0_in
            z_core_out, loop_cos_val, gate_mean_val = self._run_global_core(z_core_in)
            z0_out = self.core_out_proj(z_core_out) if self.is_asymmetric else z_core_out

        # 5. Stage-0 EMA smoothing + STE upsampling + residual skip
        h_dec = self._upsample(z0_out, p0_sel, slot0, p0, b0, self.res_proj(h_enc))

        # 6. Local byte decoder -> 288-way logits
        for block in self.dec_blocks:
            h_dec = block(h_dec, cos, sin, block_mask=block_mask, attn_mask=attn_mask)

        logits = self.lm_head(self.final_norm(h_dec))
        ce_loss: torch.Tensor | None = None
        total_loss: torch.Tensor | None = None
        if targets is not None:
            if (
                self.training
                and self.cfg.target_bits_per_chunk > 0.0
                and self.cfg.n_stages == 1
                and bool((targets != -100).all())
            ):
                tok_ce = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    ignore_index=-100,
                    reduction="none",
                ).view(bsz, seq_len)
                valid_t = targets != -100
                ce_loss = tok_ce.sum() / valid_t.sum().clamp(min=1)
                seq_bpb = (tok_ce.detach().sum(dim=1) / valid_t.sum(dim=1).clamp(min=1)) / math.log(2.0)
                adaptive_n = (self.cfg.target_bits_per_chunk / seq_bpb.clamp(min=0.25)).clamp(
                    min=self.cfg.min_target_ratio,
                    max=self.cfg.max_target_ratio,
                )
                ratio_loss = self.router.compute_ratio_loss(p0, b0, adaptive_n)
            else:
                ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            total_loss = (
                ce_loss + self.cfg.ratio_loss_weight * ratio_loss.to(ce_loss.dtype)
                if self.training
                else ce_loss
            )

        if return_aux:
            actual_ratio = float(seq_len) / max(float(counts_top.float().mean().item()), 1.0)
            aux = {
                "ce_loss": float(ce_loss.detach().item()) if ce_loss is not None else 0.0,
                "ratio_loss": float(ratio_loss.detach().item()),
                "compression_ratio": round(actual_ratio, 3),
                "stage0_ratio": round(stage0_ratio_val, 3),
                "stage1_ratio": round(stage1_ratio_val, 3),
                "mean_chunks": round(float(counts_top.float().mean().item()), 1),
                "loop_cos": round(loop_cos_val, 4),
                "loop_gate_mean": round(gate_mean_val, 4),
                "boundary_mask": b_top_byte.detach(),
                "boundary_probs": p0.detach(),
            }
            return logits, total_loss, aux
        return logits, total_loss

    @torch.no_grad()
    def compute_health_vitals(self, input_ids: torch.Tensor) -> dict[str, float]:
        was_training = self.training
        self.eval()
        max_w_rms = 0.0
        for name, p in self.named_parameters():
            if p.ndim >= 2 and "tok_emb" not in name and "lm_head" not in name and "router" not in name:
                wrms = float(p.detach().float().pow(2).mean().sqrt().item())
                max_w_rms = max(max_w_rms, wrms)
        amp = input_ids.is_cuda
        with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=amp):
            logits, _, aux = self(input_ids, return_aux=True)  # type: ignore[misc]
        max_logit = float(logits.detach().float().abs().max().item())
        # Measure final hidden RMS before final_norm via quick check on logits proxy or enc/dec
        _bsz, seq_len = input_ids.shape
        cos = self.rope_cos[:, :, :seq_len, :]
        sin = self.rope_sin[:, :, :seq_len, :]
        bm, am = self._get_local_masks(seq_len, input_ids.device)
        with torch.amp.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16, enabled=amp):
            h = self.tok_emb(input_ids)
            for blk in self.enc_blocks:
                h = blk(h, cos, sin, block_mask=bm, attn_mask=am)
        act_rms = float(h.detach().float().pow(2).mean().sqrt().item())
        if was_training:
            self.train()
        return {
            "max_w_rms": round(max_w_rms, 5),
            "act_rms": round(act_rms, 3),
            "max_logit": round(max_logit, 2),
            "loop_cos": float(aux["loop_cos"]),
            "loop_gate_mean": float(aux["loop_gate_mean"]),
            "compression_ratio": float(aux["compression_ratio"]),
        }

    @torch.no_grad()
    def inspect_chunks(self, text: str, tokenizer: Any, device: torch.device) -> list[str]:
        """Return the learned UTF-8 byte chunks produced by the H-Net router on a sample string."""
        self.eval()
        ids = tokenizer.encode(text, add_bos=False, add_eos=False)
        if not ids:
            return []
        x = torch.tensor([ids], dtype=torch.long, device=device)
        _, _, aux = self(x, return_aux=True)  # type: ignore[misc]
        b_mask = aux["boundary_mask"][0].tolist()
        chunks: list[list[int]] = []
        for tid, is_start in zip(ids, b_mask, strict=True):
            if is_start or not chunks:
                chunks.append([tid])
            else:
                chunks[-1].append(tid)
        return [tokenizer.decode(c, skip_special_tokens=False) for c in chunks]

    @staticmethod
    def _utf8_valid_next_token_mask(seq_ids: list[int], vocab_size: int, device: torch.device) -> torch.Tensor:
        """Exact 4-state UTF-8 FSM mask: guarantees 100% valid UTF-8 and no mid-char special tokens."""
        pending = 0
        trail: list[int] = []
        for tid in reversed(seq_ids[-3:]):
            if tid >= 256:
                break
            trail.append(tid)
            if (tid & 0xC0) != 0x80:
                break
        if trail:
            lead = trail[-1]
            have_cont = len(trail) - 1
            if 0xC2 <= lead <= 0xDF:
                pending = max(0, 1 - have_cont)
            elif 0xE0 <= lead <= 0xEF:
                pending = max(0, 2 - have_cont)
            elif 0xF0 <= lead <= 0xF4:
                pending = max(0, 3 - have_cont)

        mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        if pending > 0:
            lo, hi = 0x80, 0xBF
            if len(trail) == 1:
                lead = trail[0]
                if lead == 0xE0:
                    lo = 0xA0
                elif lead == 0xED:
                    hi = 0x9F
                elif lead == 0xF0:
                    lo = 0x90
                elif lead == 0xF4:
                    hi = 0x8F
            mask[lo : hi + 1] = True
        else:
            mask[0x00:0x80] = True
            mask[0xC2:0xF5] = True
            if vocab_size > 256:
                mask[256:vocab_size] = True
        return mask

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int | None = 40,
        eos_token_id: int | None = None,
        enforce_utf8: bool = True,
    ) -> torch.Tensor:
        self.eval()
        out = input_ids
        amp = out.is_cuda
        for _ in range(max_new_tokens):
            ctx = out[:, -self.cfg.max_seq_len :]
            with torch.amp.autocast(device_type=ctx.device.type, dtype=torch.bfloat16, enabled=amp):
                logits, _ = self(ctx)
            next_logits = logits[:, -1, :].float()
            if enforce_utf8:
                for b_idx in range(out.size(0)):
                    valid = self._utf8_valid_next_token_mask(out[b_idx].tolist(), next_logits.size(-1), out.device)
                    next_logits[b_idx].masked_fill_(~valid, -float("inf"))
            if temperature <= 0.0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(next_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            out = torch.cat([out, next_tok], dim=1)
            if eos_token_id is not None and bool((next_tok == eos_token_id).all()):
                break
        return out
