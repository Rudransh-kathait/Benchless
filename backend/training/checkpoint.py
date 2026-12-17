"""Checkpoint saving, loading, and inspection utilities."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from backend.model.config import GPTConfig
from backend.model.tokenizer import BPETokenizer
from backend.model.transformer import GPTModel


class CheckpointError(RuntimeError):
    """Raised when saving or loading a checkpoint fails."""


def save_checkpoint(
    path: str | Path,
    model: GPTModel,
    tokenizer: BPETokenizer,
    step: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    train_losses: Optional[List[float]] = None,
    val_losses: Optional[List[float]] = None,
    dataset_name: Optional[str] = None,
) -> Path:
    """Persist model weights, optimizer state, config, and tokenizer to disk."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "config": model.config.to_dict(),
        "tokenizer": tokenizer.to_dict(),
        "step": int(step),
        "train_losses": list(train_losses or []),
        "val_losses": list(val_losses or []),
        "dataset_name": dataset_name,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp_path = dest.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(dest)
    return dest


def load_checkpoint(
    path: str | Path,
    device: torch.device,
) -> Tuple[GPTModel, BPETokenizer, Dict[str, Any]]:
    """Load a saved checkpoint onto the requested device."""
    src = Path(path)
    if not src.exists() or not src.is_file():
        raise CheckpointError(f"Checkpoint file not found: {src}")

    try:
        payload = torch.load(src, map_location=device, weights_only=False)
    except Exception as exc:
        raise CheckpointError(f"Failed to read checkpoint '{src.name}': {exc}") from exc

    required_keys = {"model_state_dict", "config", "tokenizer"}
    if not isinstance(payload, dict) or not required_keys.issubset(payload.keys()):
        raise CheckpointError(f"Checkpoint '{src.name}' is missing required fields.")

    try:
        config = GPTConfig.from_dict(payload["config"])
        tokenizer = BPETokenizer.from_dict(payload["tokenizer"])
        # Ensure config.vocab_size matches tokenizer exactly.
        if config.vocab_size != tokenizer.vocab_size:
            config.vocab_size = tokenizer.vocab_size
        model = GPTModel(config).to(device)
        model.load_state_dict(payload["model_state_dict"])
    except Exception as exc:
        raise CheckpointError(f"Failed to reconstruct model from '{src.name}': {exc}") from exc

    return model, tokenizer, payload


def list_checkpoints(checkpoints_dir: str | Path) -> List[Dict[str, Any]]:
    """List saved .pt checkpoints with lightweight metadata."""
    root = Path(checkpoints_dir)
    root.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, Any]] = []
    for path in sorted(root.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True):
        stat = path.stat()
        meta: Dict[str, Any] = {
            "filename": path.name,
            "path": str(path),
            "size_bytes": stat.st_size,
            "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            "step": 0,
            "dataset_name": None,
            "embed_dim": None,
            "num_layers": None,
            "vocab_size": None,
        }
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(payload, dict):
                meta["step"] = int(payload.get("step", 0))
                meta["dataset_name"] = payload.get("dataset_name")
                cfg = payload.get("config", {})
                meta["embed_dim"] = cfg.get("embed_dim")
                meta["num_layers"] = cfg.get("num_layers")
                meta["vocab_size"] = cfg.get("vocab_size")
        except Exception:
            meta["corrupted"] = True
        items.append(meta)
    return items
