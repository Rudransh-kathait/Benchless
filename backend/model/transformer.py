"""Modular GPT Decoder-only Transformer Architecture."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GPTConfig
from .attention import CausalMultiHeadSelfAttention


class TokenEmbedding(nn.Module):
    """Maps discrete integer token IDs to dense embedding vectors."""

    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(token_ids)

    @property
    def weight(self) -> nn.Parameter:
        return self.embedding.weight


class PositionalEmbedding(nn.Module):
    """Learned absolute positional embeddings for sequence order awareness."""

    def __init__(self, max_seq_len: int, embed_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(max_seq_len, embed_dim)

    def forward(self, seq_len: int, device: torch.device) -> torch.Tensor:
        positions = torch.arange(0, seq_len, dtype=torch.long, device=device)
        return self.embedding(positions)


class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network (MLP) with GELU activation."""

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        hidden_dim = config.embed_dim * config.ffn_multiplier
        self.fc_in = nn.Linear(config.embed_dim, hidden_dim, bias=config.bias)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(hidden_dim, config.embed_dim, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc_in(x)
        x = self.act(x)
        x = self.fc_out(x)
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """
    Pre-LN Decoder Transformer Block:
      1. LayerNorm -> Masked Multi-Head Self-Attention -> Residual Connection
      2. LayerNorm -> Feed-Forward Network -> Residual Connection
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.embed_dim)
        self.attn = CausalMultiHeadSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.embed_dim)
        self.ffn = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_weights = self.attn(self.ln_1(x), return_weights=return_weights)
        x = x + attn_out
        x = x + self.ffn(self.ln_2(x))
        return x, attn_weights


class GPTModel(nn.Module):
    """
    Benchless GPT Decoder-only Transformer Language Model.

    Pipeline:
      Token IDs -> Token Embedding + Positional Embedding -> Dropout
      -> N x Transformer Blocks -> Final LayerNorm -> Linear LM Head -> Logits
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = TokenEmbedding(config.vocab_size, config.embed_dim)
        self.position_embedding = PositionalEmbedding(config.max_seq_len, config.embed_dim)
        self.emb_dropout = nn.Dropout(config.dropout)

        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.num_layers)]
        )
        self.ln_f = nn.LayerNorm(config.embed_dim)
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        # Weight tying between token embedding and output projection head.
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        # Scale residual output projections following GPT-2 initialization.
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc_out.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.num_layers))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[torch.Tensor]]]:
        """
        Args:
            input_ids: LongTensor of shape (B, T)
            targets: Optional LongTensor of shape (B, T) for cross-entropy loss
            return_attention: Whether to return per-layer attention matrices
        Returns:
            logits: FloatTensor of shape (B, T, vocab_size)
            loss: Scalar cross-entropy loss if targets provided, else None
            attentions: List of (B, H, T, T) tensors if return_attention=True
        """
        bsz, seq_len = input_ids.size()
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds max_seq_len ({self.config.max_seq_len})."
            )

        tok_emb = self.token_embedding(input_ids)
        pos_emb = self.position_embedding(seq_len, input_ids.device).unsqueeze(0)
        x = self.emb_dropout(tok_emb + pos_emb)

        attentions: Optional[List[torch.Tensor]] = [] if return_attention else None
        for block in self.blocks:
            x, attn_weights = block(x, return_weights=return_attention)
            if return_attention and attn_weights is not None and attentions is not None:
                attentions.append(attn_weights)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss: Optional[torch.Tensor] = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=self.config.pad_token_id,
            )

        return logits, loss, attentions

    @torch.no_grad()
    def predict_next_token_probs(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Compute softmax probability distribution for the next token."""
        logits, _, _ = self.forward(input_ids)
        return F.softmax(logits[:, -1, :], dim=-1)

    def count_parameters(self) -> Dict[str, int]:
        """Return unique parameter counts (accounting for tied weights)."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
        }

    def architecture_summary(self) -> Dict[str, Any]:
        counts = self.count_parameters()
        return {
            **self.config.to_dict(),
            **counts,
        }
