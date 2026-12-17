"""Autoregressive GPT text generation engine with temperature, top-k, top-p, and repetition penalty."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Dict, Generator, List, Optional, Any

import torch
import torch.nn.functional as F

from backend.model.tokenizer import BPETokenizer
from backend.model.transformer import GPTModel


@dataclass
class GenerationConfig:
    max_new_tokens: int = 120
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.15
    stop_tokens: List[str] = field(
        default_factory=lambda: [BPETokenizer.EOS_TOKEN, BPETokenizer.USER_TOKEN]
    )


def _apply_repetition_penalty(
    logits: torch.Tensor,
    generated_ids: torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    if penalty == 1.0 or generated_ids.numel() == 0:
        return logits
    unique_ids = torch.unique(generated_ids)
    score = logits[0, unique_ids]
    # Standard CTRL/HuggingFace repetition penalty rule.
    score = torch.where(score < 0, score * penalty, score / penalty)
    logits[0, unique_ids] = score
    return logits


def _filter_top_k_top_p(
    logits: torch.Tensor,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    vocab_size = logits.size(-1)
    if top_k > 0 and top_k < vocab_size:
        top_k_vals, _ = torch.topk(logits, top_k, dim=-1)
        min_val = top_k_vals[:, -1].unsqueeze(-1)
        logits = torch.where(logits < min_val, torch.full_like(logits, float("-inf")), logits)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift mask right so the first token exceeding top_p is kept.
        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
        sorted_indices_to_remove[:, 0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove
        )
        logits = logits.masked_fill(indices_to_remove, float("-inf"))

    return logits


def stream_generate(
    model: GPTModel,
    tokenizer: BPETokenizer,
    prompt: str,
    config: GenerationConfig,
    device: torch.device,
    abort_event: Optional[threading.Event] = None,
) -> Generator[Dict[str, Any], None, None]:
    """
    Stream next-token predictions one token at a time using trained/active model weights.
    Uses model.eval() and torch.no_grad() for memory-efficient inference.
    """
    if not prompt or not prompt.strip():
        raise ValueError("Prompt cannot be empty.")

    prompt_ids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    if not prompt_ids:
        raise ValueError("Prompt did not produce any valid tokens.")

    max_ctx = model.config.max_seq_len
    if len(prompt_ids) > max_ctx:
        prompt_ids = prompt_ids[-max_ctx:]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    stop_id_set = {
        tokenizer.token_to_id[s]
        for s in config.stop_tokens
        if s in tokenizer.token_to_id
    }

    was_training = model.training
    model.eval()
    start_time = time.perf_counter()
    generated_ids: List[int] = []
    emitted_text = ""

    try:
        with torch.no_grad():
            for step_idx in range(config.max_new_tokens):
                if abort_event is not None and abort_event.is_set():
                    break

                idx_cond = input_ids[:, -max_ctx:]
                logits, _, _ = model(idx_cond)
                next_token_logits = logits[:, -1, :].clone()

                next_token_logits = _apply_repetition_penalty(
                    next_token_logits,
                    input_ids,
                    config.repetition_penalty,
                )

                if config.temperature <= 0.0:
                    next_id_tensor = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_token_logits / config.temperature
                    filtered = _filter_top_k_top_p(scaled, config.top_k, config.top_p)
                    probs = F.softmax(filtered, dim=-1)
                    # Guard against degenerate all-inf probabilities.
                    if torch.isnan(probs).any() or probs.sum() <= 0:
                        next_id_tensor = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                    else:
                        next_id_tensor = torch.multinomial(probs, num_samples=1)

                next_id = int(next_id_tensor.item())
                if next_id in stop_id_set:
                    break

                input_ids = torch.cat([input_ids, next_id_tensor], dim=1)
                generated_ids.append(next_id)

                decoded_so_far = tokenizer.decode(generated_ids, skip_special_tokens=True)

                # Stop early if a multi-token stop string appears in decoded output.
                stopped_by_str = False
                for stop_str in config.stop_tokens:
                    if stop_str and stop_str in decoded_so_far:
                        clean_cut = decoded_so_far.split(stop_str, 1)[0]
                        delta = clean_cut[len(emitted_text) :]
                        if delta:
                            yield {
                                "token": delta,
                                "token_id": next_id,
                                "step": step_idx + 1,
                                "finished": False,
                            }
                            emitted_text = clean_cut
                        stopped_by_str = True
                        break
                if stopped_by_str:
                    break

                delta = decoded_so_far[len(emitted_text) :]
                emitted_text = decoded_so_far
                if delta:
                    yield {
                        "token": delta,
                        "token_id": next_id,
                        "step": step_idx + 1,
                        "finished": False,
                    }

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        yield {
            "token": "",
            "finished": True,
            "stopped": bool(abort_event is not None and abort_event.is_set()),
            "text": emitted_text,
            "tokens_generated": len(generated_ids),
            "duration_ms": round(elapsed_ms, 2),
        }
    finally:
        if was_training:
            model.train()


def generate_text(
    model: GPTModel,
    tokenizer: BPETokenizer,
    prompt: str,
    config: GenerationConfig,
    device: torch.device,
    abort_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    """Run non-streaming generation and return the final text and telemetry."""
    final_payload: Dict[str, Any] = {
        "text": "",
        "tokens_generated": 0,
        "duration_ms": 0.0,
        "stopped": False,
    }
    for chunk in stream_generate(model, tokenizer, prompt, config, device, abort_event):
        if chunk.get("finished"):
            final_payload = chunk
    return final_payload
