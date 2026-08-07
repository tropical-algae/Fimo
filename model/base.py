from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from configs.v1.model import ModelConfig



class RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: Tensor) -> Tensor:
        input_dtype = x.dtype

        x_fp32 = x.float()

        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)

        x_norm = x_fp32 * torch.rsqrt(variance + self.eps)

        return (self.weight * x_norm).to(input_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()

        if head_dim % 2 != 0:
            raise ValueError("head_dim must be even")

        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        inv_freq = 1.0 / (theta **  torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)

        cos = freqs.cos()
        sin = freqs.sin()

        self.register_buffer(
            "cos_cached",
            cos,
            persistent=False,
        )

        self.register_buffer(
            "sin_cached",
            sin,
            persistent=False,
        )

    def forward(
        self,
        q: Tensor,
        k: Tensor,
    ) -> tuple[Tensor, Tensor]:

        seq_len = q.size(-2)

        if seq_len > self.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_seq_len={self.max_seq_len}")

        cos = self.cos_cached[:seq_len]
        sin = self.sin_cached[:seq_len]

        # [T, D/2]
        #
        # q:
        # [B, Hq, T, D]
        #
        # reshape for broadcasting:
        # [1, 1, T, D/2]

        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        return q, k


def apply_rope(
    x: Tensor,
    cos: Tensor,
    sin: Tensor,
) -> Tensor:

    # Pair adjacent dimensions:
    #
    # [..., D]
    #
    # ->
    #
    # [..., D/2, 2]

    x_pairs = x.float().reshape(
        *x.shape[:-1],
        -1,
        2,
    )

    x_even = x_pairs[..., 0]
    x_odd = x_pairs[..., 1]

    rotated_even = (x_even * cos - x_odd * sin)
    rotated_odd = (x_even * sin + x_odd * cos)

    out = torch.stack([rotated_even, rotated_odd], dim=-1)
    out = out.flatten(-2)

    return out.to(x.dtype)


def repeat_kv(
    x: Tensor,
    num_groups: int,
) -> Tensor:
    """
    x:
        [B, Hkv, T, D]

    returns:
        [B, Hq, T, D]
    """

    if num_groups == 1:
        return x

    return x.repeat_interleave(
        num_groups,
        dim=1,
    )


class SelfAttention(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
    ) -> None:
        super().__init__()

        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.attention_impl = config.attention_impl

        q_dim = self.num_attention_heads * self.head_dim
        kv_dim = self.num_key_value_heads * self.head_dim

        self.q_proj = nn.Linear(self.hidden_size, q_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, self.hidden_size, bias=False)
        self.rope = RotaryEmbedding(
            head_dim=self.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # q:
        # [B, T, Hq * D]
        #
        # ->
        #
        # [B, Hq, T, D]

        q = q.view(
            batch_size,
            seq_len,
            self.num_attention_heads,
            self.head_dim,
        ).transpose(1, 2)

        # k/v:
        #
        # [B, T, Hkv * D]
        #
        # ->
        #
        # [B, Hkv, T, D]

        k = k.view(
            batch_size,
            seq_len,
            self.num_key_value_heads,
            self.head_dim,
        ).transpose(1, 2)

        v = v.view(
            batch_size,
            seq_len,
            self.num_key_value_heads,
            self.head_dim,
        ).transpose(1, 2)
        q, k = self.rope(q, k)

        k = repeat_kv(k, self.num_key_value_groups)
        v = repeat_kv(v, self.num_key_value_groups)

        # At this point:
        #
        # q/k/v:
        # [B, Hq, T, D]

        if self.attention_impl == "reference":
            out = self._reference_attention(q, k, v)

        elif self.attention_impl == "sdpa":
            out = self._sdpa_attention(q, k, v)

        else:
            raise ValueError(f"unknown attention implementation: {self.attention_impl}")

        # [B, H, T, D]
        #
        # ->
        #
        # [B, T, H, D]
        #
        # ->
        #
        # [B, T, hidden_size]

        out = out.transpose(1, 2).contiguous()
        out = out.view(batch_size, seq_len, self.hidden_size)

        return self.o_proj(out)

    def _reference_attention(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
    ) -> Tensor:

        scale = 1.0 / math.sqrt(self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1))
        scores = scores * scale
        seq_len = q.size(-2)
        causal_mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                device=q.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )

        scores = scores.masked_fill(causal_mask, float("-inf"))
        attn_weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.matmul(attn_weights, v)

        return out

    def _sdpa_attention(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
    ) -> Tensor:

        return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)


class SwiGLUMLP(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
    ) -> None:
        super().__init__()

        self.gate_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
        )

        self.up_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=False,
        )

        self.down_proj = nn.Linear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
        )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:

        gate = self.gate_proj(x)
        up = self.up_proj(x)
        return self.down_proj(F.silu(gate) * up)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
    ) -> None:
        super().__init__()

        self.attn_norm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )

        self.attention = SelfAttention(config)
        self.mlp_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = SwiGLUMLP(config)

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:

        # Pre-Norm + Residual
        x = x + self.attention(self.attn_norm(x))

        # Pre-Norm + Residual
        x = x + self.mlp(self.mlp_norm(x))

        return x


class DecoderModel(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
    ) -> None:
        super().__init__()

        self.config = config

        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
        )

        self.layers = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )

        self.final_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: Tensor,
    ) -> Tensor:
        x = self.embed_tokens(input_ids)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)

        return x


class FimoLM(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
    ) -> None:
        super().__init__()

        self.config = config
        self.model = DecoderModel(config)
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
        )

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:

        hidden_states = self.model(input_ids)
        logits = self.lm_head(hidden_states)
        loss = None

        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return logits, loss
