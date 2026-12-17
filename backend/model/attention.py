"""Scaled Dot-Product Attention and Masked Multi-Head Self-Attention."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GPTConfig


class ScaledDotProductAttention(nn.Module):
    """
    Computes Causal Scaled Dot-Product Attention:
        Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k) + causal_mask) @ V
    """

    def __init__(self, max_seq_len: int, head_dim: int, dropout: float) -> None:
        super().__init__()
        self.scale = 1.0 / math.sqrt(head_dim)
        self.attn_dropout = nn.Dropout(dropout)

        # Pre-computed lower-triangular causal mask so token t only attends to <= t.
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, max_seq_len, max_seq_len), persistent=False)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            q, k, v: Tensors of shape (B, H, T, D_h)
            return_weights: Whether to return attention probability matrix (B, H, T, T).
        """
        seq_len = q.size(-2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply causal mask: mask out upper-triangular future positions.
        causal_mask = self.causal_mask[:, :, :seq_len, :seq_len]
        scores = scores.masked_fill(~causal_mask, float("-inf"))

        attn_probs = F.softmax(scores, dim=-1)
        dropped_probs = self.attn_dropout(attn_probs)
        out = torch.matmul(dropped_probs, v)

        if return_weights:
            return out, attn_probs
        return out, None


class CausalMultiHeadSelfAttention(nn.Module):
    """
    Masked Multi-Head Self-Attention layer for decoder-only GPT blocks.
    Projects input embeddings into Q, K, V across `num_heads` parallel subspaces,
    computes causal scaled dot-product attention, and projects back to `embed_dim`.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.embed_dim = config.embed_dim
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads

        # Combined linear projection for Query, Key, Value for efficiency.
        self.qkv_proj = nn.Linear(config.embed_dim, 3 * config.embed_dim, bias=config.bias)
        self.attention = ScaledDotProductAttention(
            max_seq_len=config.max_seq_len,
            head_dim=self.head_dim,
            dropout=config.dropout,
        )
        self.out_proj = nn.Linear(config.embed_dim, config.embed_dim, bias=config.bias)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Tensor of shape (B, T, C) where C == embed_dim.
        """
        bsz, seq_len, embed_dim = x.size()

        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(self.embed_dim, dim=-1)

        # Reshape from (B, T, C) -> (B, H, T, D_h)
        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        attn_out, attn_weights = self.attention(q, k, v, return_weights=return_weights)

        # Concatenate heads: (B, H, T, D_h) -> (B, T, C)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, embed_dim)
        out = self.resid_dropout(self.out_proj(attn_out))
        return out, attn_weights
