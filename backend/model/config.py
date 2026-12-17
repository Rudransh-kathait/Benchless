"""Configuration definitions for the Benchless GPT Transformer model."""

from dataclasses import dataclass, asdict
from typing import Dict, Any


@dataclass
class GPTConfig:
    """Hyperparameters for the decoder-only GPT Transformer."""

    vocab_size: int = 512
    embed_dim: int = 128
    num_heads: int = 4
    num_layers: int = 4
    max_seq_len: int = 128
    dropout: float = 0.1
    learning_rate: float = 3e-3
    ffn_multiplier: int = 4
    bias: bool = True
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.vocab_size < 16:
            raise ValueError(f"vocab_size must be >= 16, got {self.vocab_size}")
        if self.embed_dim < 16:
            raise ValueError(f"embed_dim must be >= 16, got {self.embed_dim}")
        if self.num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {self.num_heads}")
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.num_layers < 1 or self.num_layers > 24:
            raise ValueError(f"num_layers must be between 1 and 24, got {self.num_layers}")
        if self.max_seq_len < 16 or self.max_seq_len > 2048:
            raise ValueError(f"max_seq_len must be between 16 and 2048, got {self.max_seq_len}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}")
        if self.ffn_multiplier < 1:
            raise ValueError(f"ffn_multiplier must be >= 1, got {self.ffn_multiplier}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GPTConfig":
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


MODEL_PRESETS: Dict[str, Dict[str, Any]] = {
    "cpu_nano": {
        "label": "Nano (Ultra-Fast CPU)",
        "embed_dim": 64,
        "num_heads": 4,
        "num_layers": 2,
        "max_seq_len": 96,
        "vocab_size": 384,
        "dropout": 0.1,
        "learning_rate": 5e-3,
    },
    "cpu_lite": {
        "label": "Lite Default (Smooth CPU)",
        "embed_dim": 128,
        "num_heads": 4,
        "num_layers": 4,
        "max_seq_len": 128,
        "vocab_size": 512,
        "dropout": 0.1,
        "learning_rate": 3e-3,
    },
    "balanced": {
        "label": "Balanced (Higher Capacity)",
        "embed_dim": 192,
        "num_heads": 6,
        "num_layers": 6,
        "max_seq_len": 192,
        "vocab_size": 1024,
        "dropout": 0.1,
        "learning_rate": 1.5e-3,
    },
}
