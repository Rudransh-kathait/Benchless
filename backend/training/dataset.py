"""Dataset loading, preprocessing, tokenization, and batching utilities."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple, Any

import torch

from backend.model.tokenizer import BPETokenizer


class DatasetError(ValueError):
    """Raised when a dataset is missing, malformed, empty, or too small."""


def clean_text(raw_text: str) -> str:
    """Normalize line endings and collapse excessive whitespace without altering meaning."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Strip trailing spaces on each line.
    lines = [line.rstrip() for line in text.split("\n")]
    cleaned = "\n".join(lines).strip()
    # Collapse 3+ consecutive newlines into 2.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


class TextDatasetManager:
    """Handles reading, splitting, and memory-efficient mini-batch sampling."""

    MIN_CHARS = 40
    MIN_TOKENS = 16

    def __init__(self, datasets_dir: str | Path) -> None:
        self.datasets_dir = Path(datasets_dir)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)

    def list_datasets(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for path in sorted(self.datasets_dir.glob("*.txt")):
            stat = path.stat()
            try:
                content = path.read_text(encoding="utf-8", errors="replace")
                line_count = len(content.splitlines())
                char_count = len(content)
                preview = content[:240]
            except OSError:
                line_count = 0
                char_count = 0
                preview = ""
            items.append(
                {
                    "name": path.name,
                    "size_bytes": stat.st_size,
                    "lines": line_count,
                    "chars": char_count,
                    "preview": preview,
                }
            )
        return items

    def resolve_dataset_path(self, filename: str) -> Path:
        safe_name = Path(filename).name
        if not safe_name or not safe_name.endswith(".txt"):
            raise DatasetError("Dataset filename must be a valid .txt file.")
        path = self.datasets_dir / safe_name
        if not path.exists() or not path.is_file():
            raise DatasetError(f"Dataset '{safe_name}' not found in datasets directory.")
        return path

    def save_uploaded_dataset(self, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
        safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", Path(filename).name)
        if not safe_name.endswith(".txt"):
            raise DatasetError("Only .txt text corpus files are supported.")
        if not raw_bytes:
            raise DatasetError("Uploaded file is empty.")

        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise DatasetError("Dataset must be valid UTF-8 encoded plain text.") from exc

        cleaned = clean_text(text)
        if len(cleaned) < self.MIN_CHARS:
            raise DatasetError(
                f"Dataset is too small ({len(cleaned)} characters). Please provide at least {self.MIN_CHARS} characters of text."
            )

        dest = self.datasets_dir / safe_name
        dest.write_text(cleaned, encoding="utf-8")
        return {
            "name": safe_name,
            "size_bytes": dest.stat().st_size,
            "lines": len(cleaned.splitlines()),
            "chars": len(cleaned),
        }

    def load_and_prepare(
        self,
        filename: str,
        tokenizer: BPETokenizer,
        train_split_ratio: float = 0.9,
        retrain_tokenizer: bool = True,
        target_vocab_size: Optional[int] = None,
    ) -> "PreparedDataset":
        path = self.resolve_dataset_path(filename)
        try:
            raw = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise DatasetError(f"Dataset '{filename}' is not valid UTF-8 text.") from exc

        cleaned = clean_text(raw)
        if len(cleaned) < self.MIN_CHARS:
            raise DatasetError(
                f"Dataset '{filename}' is too small ({len(cleaned)} characters). Minimum required is {self.MIN_CHARS} characters."
            )

        if retrain_tokenizer:
            tokenizer.train(cleaned, target_vocab_size=target_vocab_size)

        token_ids = tokenizer.encode(cleaned, add_bos=True, add_eos=True)
        if len(token_ids) < self.MIN_TOKENS:
            raise DatasetError(
                f"Tokenized dataset '{filename}' only produced {len(token_ids)} tokens (minimum {self.MIN_TOKENS} required)."
            )

        data_tensor = torch.tensor(token_ids, dtype=torch.long)
        split_idx = int(len(data_tensor) * train_split_ratio)
        # Ensure both train and val splits always have at least a few tokens.
        split_idx = max(8, min(split_idx, len(data_tensor) - 4))
        train_data = data_tensor[:split_idx]
        val_data = data_tensor[split_idx:]

        return PreparedDataset(
            name=path.name,
            train_data=train_data,
            val_data=val_data,
            total_tokens=len(data_tensor),
            total_chars=len(cleaned),
        )


class PreparedDataset:
    """Holds tokenized train/validation splits and yields CPU/GPU mini-batches."""

    def __init__(
        self,
        name: str,
        train_data: torch.Tensor,
        val_data: torch.Tensor,
        total_tokens: int,
        total_chars: int,
    ) -> None:
        self.name = name
        self.train_data = train_data
        self.val_data = val_data
        self.total_tokens = total_tokens
        self.total_chars = total_chars

    def get_batch(
        self,
        split: str,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        data = self.train_data if split == "train" else self.val_data
        available = len(data) - 1
        if available < 1:
            raise DatasetError(f"{split} split is too small to sample sequences.")

        effective_seq_len = min(seq_len, available)
        max_start = len(data) - effective_seq_len - 1
        if max_start <= 0:
            starts = torch.zeros(batch_size, dtype=torch.long)
        else:
            starts = torch.randint(0, max_start + 1, (batch_size,))

        x = torch.stack([data[i : i + effective_seq_len] for i in starts])
        y = torch.stack([data[i + 1 : i + 1 + effective_seq_len] for i in starts])
        return x.to(device), y.to(device)
