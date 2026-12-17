"""Model inspection, configuration, and checkpoint management routes."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
import torch
import torch.nn.functional as F

from backend.model.config import GPTConfig, MODEL_PRESETS
from backend.services.state import get_app_state
from backend.training.checkpoint import (
    CheckpointError,
    list_checkpoints,
    load_checkpoint,
    save_checkpoint,
)

router = APIRouter(prefix="/api/model", tags=["model"])


class ModelConfigRequest(BaseModel):
    vocab_size: int = Field(default=512, ge=16, le=32000)
    embed_dim: int = Field(default=128, ge=16, le=1024)
    num_heads: int = Field(default=4, ge=1, le=32)
    num_layers: int = Field(default=4, ge=1, le=24)
    max_seq_len: int = Field(default=128, ge=16, le=2048)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    learning_rate: float = Field(default=3e-3, gt=0.0, le=1.0)
    dataset_name: Optional[str] = "sample.txt"


class SaveCheckpointRequest(BaseModel):
    filename: str = Field(default="manual_checkpoint.pt", min_length=1, max_length=120)


class LoadCheckpointRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=120)


class InspectPromptRequest(BaseModel):
    text: str = Field(default="Hello! Who are you?", min_length=1, max_length=500)
    layer_index: int = Field(default=0, ge=0)
    head_index: int = Field(default=0, ge=0)


@router.get("/info")
def get_model_info():
    state = get_app_state()
    with state.lock:
        params = state.model.count_parameters()
        cfg = state.config.to_dict()
        return {
            "name": "Benchless GPT",
            "model_class": type(state.model).__name__,
            "tokenizer_class": type(state.tokenizer).__name__,
            "status": "trained" if state.training_step > 0 and state.checkpoint_path else "untrained",
            "model_loaded": state.model is not None,
            "training_step": state.training_step,
            "training_status": state.trainer.status,
            "checkpoint_path": Path(state.checkpoint_path).name if state.checkpoint_path else None,
            "checkpoint_full_path": state.checkpoint_path,
            "device": str(state.device),
            "device_name": state.device_name,
            "cuda_available": state.cuda_available,
            "num_parameters": params["total_parameters"],
            "trainable_parameters": params["trainable_parameters"],
            "vocab_size": state.tokenizer.vocab_size,
            "num_merges": len(state.tokenizer.merges),
            "config": cfg,
            "presets": MODEL_PRESETS,
        }


@router.post("/config")
def update_model_config(req: ModelConfigRequest):
    state = get_app_state()
    try:
        new_cfg = GPTConfig(
            vocab_size=req.vocab_size,
            embed_dim=req.embed_dim,
            num_heads=req.num_heads,
            num_layers=req.num_layers,
            max_seq_len=req.max_seq_len,
            dropout=req.dropout,
            learning_rate=req.learning_rate,
        )
        state.reinitialize_model(new_cfg, dataset_name=req.dataset_name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return get_model_info()


@router.get("/checkpoints")
def get_checkpoints():
    state = get_app_state()
    return {"checkpoints": list_checkpoints(state.checkpoints_dir)}


@router.post("/save")
def save_model_checkpoint(req: SaveCheckpointRequest):
    state = get_app_state()
    safe_name = Path(req.filename).name
    if not safe_name.endswith(".pt"):
        safe_name += ".pt"
    dest = state.checkpoints_dir / safe_name
    with state.lock:
        save_checkpoint(
            dest,
            model=state.model,
            tokenizer=state.tokenizer,
            step=state.training_step,
            dataset_name=state.trainer.dataset_name,
        )
        state.checkpoint_path = str(dest)
    return {
        "message": f"Checkpoint saved to {safe_name}",
        "filename": safe_name,
        "step": state.training_step,
    }


@router.post("/load")
def load_model_checkpoint(req: LoadCheckpointRequest):
    state = get_app_state()
    if state.trainer.status in ("running", "paused"):
        raise HTTPException(
            status_code=409,
            detail="Stop active training before loading a different checkpoint.",
        )

    safe_name = Path(req.filename).name
    src = state.checkpoints_dir / safe_name
    try:
        model, tokenizer, payload = load_checkpoint(src, device=state.device)
    except CheckpointError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    step = int(payload.get("step", 0))
    with state.lock:
        state.model = model
        state.tokenizer = tokenizer
        state.config = model.config
        state.training_step = step
        state.checkpoint_path = str(src)

    state.db.upsert_model_metadata(
        name="Benchless GPT",
        checkpoint_path=str(src),
        num_params=model.count_parameters()["total_parameters"],
        vocab_size=model.config.vocab_size,
        embed_dim=model.config.embed_dim,
        num_layers=model.config.num_layers,
        num_heads=model.config.num_heads,
        max_seq_len=model.config.max_seq_len,
        training_step=step,
    )
    return {
        "message": f"Loaded checkpoint {safe_name} (step {step})",
        "model": get_model_info(),
    }


@router.post("/inspect")
def inspect_forward_pass(req: InspectPromptRequest):
    """Run a real Transformer forward pass and return intermediate shapes, attention weights, and top next-token predictions."""
    state = get_app_state()
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")

    with state.lock:
        model = state.model
        tokenizer = state.tokenizer
        device = state.device

        tokens = tokenizer.encode_tokens(text)
        token_ids = tokenizer.encode(text)
        max_ctx = model.config.max_seq_len
        if len(token_ids) > max_ctx:
            tokens = tokens[-max_ctx:]
            token_ids = token_ids[-max_ctx:]

        # Cap matrix display at 20 tokens for clean frontend rendering.
        if len(token_ids) > 20:
            tokens = tokens[:20]
            token_ids = token_ids[:20]

        idx = torch.tensor([token_ids], dtype=torch.long, device=device)
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                logits, _, attentions = model(idx, return_attention=True)
                probs = F.softmax(logits[0, -1, :], dim=-1)
                top_probs, top_ids = torch.topk(probs, k=min(6, probs.size(-1)))
        finally:
            if was_training:
                model.train()

        layer_idx = min(req.layer_index, len(attentions) - 1) if attentions else 0
        head_idx = min(req.head_index, model.config.num_heads - 1)
        attn_matrix = (
            attentions[layer_idx][0, head_idx].detach().cpu().tolist()
            if attentions
            else []
        )

        top_predictions = [
            {
                "token_id": int(tid.item()),
                "token": tokenizer.id_to_token.get(int(tid.item()), "<unk>"),
                "probability": round(float(prob.item()), 4),
            }
            for prob, tid in zip(top_probs, top_ids)
        ]

        seq_len = len(token_ids)
        embed_dim = model.config.embed_dim
        return {
            "input_text": text,
            "tokens": tokens,
            "token_ids": token_ids,
            "shapes": {
                "token_ids": [1, seq_len],
                "token_embedding": [1, seq_len, embed_dim],
                "positional_embedding": [1, seq_len, embed_dim],
                "attention_matrix": [1, model.config.num_heads, seq_len, seq_len],
                "ffn_hidden": [1, seq_len, embed_dim * model.config.ffn_multiplier],
                "logits": [1, seq_len, model.config.vocab_size],
            },
            "layer_index": layer_idx,
            "head_index": head_idx,
            "num_layers": model.config.num_layers,
            "num_heads": model.config.num_heads,
            "attention_weights": [[round(v, 3) for v in row] for row in attn_matrix],
            "top_predictions": top_predictions,
        }
