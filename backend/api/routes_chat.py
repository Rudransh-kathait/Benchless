"""Chat, raw text generation, SSE token streaming, and chat history routes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Generator, Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.inference.generate import GenerationConfig, generate_text, stream_generate
from backend.model.tokenizer import BPETokenizer
from backend.services.state import get_app_state

router = APIRouter(prefix="/api", tags=["chat"])

NO_TRAINED_MODEL_MSG = (
    "No trained model available. Please train the model before starting a conversation."
)


def _require_trained_model(state: Any) -> None:
    with state.lock:
        has_checkpoint = bool(
            state.checkpoint_path and Path(state.checkpoint_path).exists()
        )
        if state.model is None or state.training_step <= 0 or not has_checkpoint:
            raise HTTPException(status_code=400, detail=NO_TRAINED_MODEL_MSG)


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    session_id: Optional[str] = None
    mode: str = Field(default="chat", pattern="^(chat|completion)$")
    max_new_tokens: int = Field(default=120, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=500)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.15, ge=1.0, le=2.5)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=120, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=0, le=500)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.15, ge=1.0, le=2.5)
    stream: bool = False


class CreateSessionRequest(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=120)


def _build_chat_prompt(state: Any, session_id: str, user_prompt: str, mode: str) -> str:
    if mode == "completion":
        return user_prompt

    history = state.db.get_session_messages(session_id)
    # Include last 4 messages so prompt fits cleanly inside small CPU context window.
    recent = history[-4:]
    turns = []
    for msg in recent:
        prefix = BPETokenizer.USER_TOKEN if msg["role"] == "user" else BPETokenizer.ASSISTANT_TOKEN
        turns.append(f"{prefix} {msg['content']}")
    turns.append(f"{BPETokenizer.USER_TOKEN} {user_prompt.strip()}")
    turns.append(f"{BPETokenizer.ASSISTANT_TOKEN} ")
    return "\n".join(turns)


def _ensure_session(state: Any, session_id: Optional[str]) -> str:
    if session_id:
        existing = state.db.get_chat_session(session_id)
        if existing:
            return session_id
    created = state.db.create_chat_session("New Chat")
    return created["id"]


@router.post("/chat")
def chat_endpoint(req: ChatRequest):
    state = get_app_state()
    _require_trained_model(state)
    prompt_clean = req.prompt.strip()
    if not prompt_clean:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    session_id = _ensure_session(state, req.session_id)
    full_prompt = _build_chat_prompt(state, session_id, prompt_clean, req.mode)

    gen_cfg = GenerationConfig(
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
    )

    if not state.generation_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Another generation is currently in progress. Stop it or wait for completion.",
        )

    try:
        state.generation_abort_event.clear()
        state.is_generating = True
        state.db.add_chat_message(
            session_id=session_id,
            role="user",
            content=prompt_clean,
            model_step=state.training_step,
        )
        with state.lock:
            model = state.model
            tokenizer = state.tokenizer
            device = state.device
            step = state.training_step
            ckpt_file = Path(state.checkpoint_path).name if state.checkpoint_path else None

        result = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=full_prompt,
            config=gen_cfg,
            device=device,
            abort_event=state.generation_abort_event,
        )
        reply_text = result.get("text", "").strip()
        assistant_msg = state.db.add_chat_message(
            session_id=session_id,
            role="assistant",
            content=reply_text,
            tokens_generated=int(result.get("tokens_generated", 0)),
            duration_ms=float(result.get("duration_ms", 0.0)),
            model_step=step,
        )
        return {
            "session_id": session_id,
            "response": reply_text,
            "message": assistant_msg,
            "tokens_generated": result.get("tokens_generated", 0),
            "duration_ms": result.get("duration_ms", 0.0),
            "stopped": result.get("stopped", False),
            "model_step": step,
            "model_class": type(model).__name__,
            "checkpoint_file": ckpt_file,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        msg = str(exc)
        if "out of memory" in msg.lower():
            msg = "Insufficient memory during inference. Try lowering max_new_tokens or context length."
        raise HTTPException(status_code=500, detail=msg) from exc
    finally:
        state.is_generating = False
        state.generation_lock.release()


@router.post("/chat/stream")
def chat_stream_endpoint(req: ChatRequest):
    state = get_app_state()
    _require_trained_model(state)
    prompt_clean = req.prompt.strip()
    if not prompt_clean:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    session_id = _ensure_session(state, req.session_id)
    full_prompt = _build_chat_prompt(state, session_id, prompt_clean, req.mode)

    gen_cfg = GenerationConfig(
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
    )

    if not state.generation_lock.acquire(blocking=False):
        raise HTTPException(
            status_code=409,
            detail="Another generation is currently in progress.",
        )

    state.generation_abort_event.clear()
    state.is_generating = True
    state.db.add_chat_message(
        session_id=session_id,
        role="user",
        content=prompt_clean,
        model_step=state.training_step,
    )

    def event_stream() -> Generator[str, None, None]:
        accumulated = ""
        tokens_count = 0
        duration_ms = 0.0
        stopped = False
        try:
            with state.lock:
                model = state.model
                tokenizer = state.tokenizer
                device = state.device
                step = state.training_step
                ckpt_file = Path(state.checkpoint_path).name if state.checkpoint_path else None
                model_cls = type(model).__name__

            yield f"data: {json.dumps({'type': 'start', 'session_id': session_id, 'model_step': step, 'model_class': model_cls, 'checkpoint_file': ckpt_file})}\n\n"

            for chunk in stream_generate(
                model=model,
                tokenizer=tokenizer,
                prompt=full_prompt,
                config=gen_cfg,
                device=device,
                abort_event=state.generation_abort_event,
            ):
                if chunk.get("finished"):
                    tokens_count = int(chunk.get("tokens_generated", 0))
                    duration_ms = float(chunk.get("duration_ms", 0.0))
                    stopped = bool(chunk.get("stopped", False))
                    final_text = (chunk.get("text") or accumulated).strip()
                    saved_msg = state.db.add_chat_message(
                        session_id=session_id,
                        role="assistant",
                        content=final_text,
                        tokens_generated=tokens_count,
                        duration_ms=duration_ms,
                        model_step=step,
                    )
                    payload = {
                        "type": "done",
                        "session_id": session_id,
                        "text": final_text,
                        "message": saved_msg,
                        "tokens_generated": tokens_count,
                        "duration_ms": duration_ms,
                        "stopped": stopped,
                        "model_step": step,
                        "model_class": model_cls,
                        "checkpoint_file": ckpt_file,
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                else:
                    delta = chunk.get("token", "")
                    accumulated += delta
                    payload = {
                        "type": "token",
                        "token": delta,
                        "step": chunk.get("step", 0),
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"
        finally:
            state.is_generating = False
            state.generation_lock.release()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/stop")
def stop_generation():
    state = get_app_state()
    state.generation_abort_event.set()
    return {"status": "stopping", "is_generating": state.is_generating}


@router.post("/generate")
def generate_endpoint(req: GenerateRequest):
    state = get_app_state()
    _require_trained_model(state)
    prompt_clean = req.prompt.strip()
    if not prompt_clean:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    gen_cfg = GenerationConfig(
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        stop_tokens=[BPETokenizer.EOS_TOKEN],
    )

    if not state.generation_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Another generation is currently active.")

    state.generation_abort_event.clear()
    state.is_generating = True

    if req.stream:
        def sse_gen() -> Generator[str, None, None]:
            try:
                with state.lock:
                    model = state.model
                    tokenizer = state.tokenizer
                    device = state.device
                for chunk in stream_generate(
                    model=model,
                    tokenizer=tokenizer,
                    prompt=prompt_clean,
                    config=gen_cfg,
                    device=device,
                    abort_event=state.generation_abort_event,
                ):
                    yield f"data: {json.dumps(chunk)}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"
            finally:
                state.is_generating = False
                state.generation_lock.release()

        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    try:
        with state.lock:
            model = state.model
            tokenizer = state.tokenizer
            device = state.device
            step = state.training_step
        result = generate_text(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt_clean,
            config=gen_cfg,
            device=device,
            abort_event=state.generation_abort_event,
        )
        return {
            "prompt": prompt_clean,
            "generated_text": result.get("text", ""),
            "tokens_generated": result.get("tokens_generated", 0),
            "duration_ms": result.get("duration_ms", 0.0),
            "stopped": result.get("stopped", False),
            "model_step": step,
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        state.is_generating = False
        state.generation_lock.release()


@router.get("/chat/history")
def get_chat_history(session_id: Optional[str] = Query(default=None)):
    state = get_app_state()
    sessions = state.db.list_chat_sessions()
    if session_id:
        messages = state.db.get_session_messages(session_id)
        return {"sessions": sessions, "active_session_id": session_id, "messages": messages}
    active_id = sessions[0]["id"] if sessions else None
    messages = state.db.get_session_messages(active_id) if active_id else []
    return {"sessions": sessions, "active_session_id": active_id, "messages": messages}


@router.post("/chat/sessions")
def create_session(req: CreateSessionRequest):
    state = get_app_state()
    session = state.db.create_chat_session(req.title)
    return {"session": session}


@router.delete("/chat/history")
def clear_chat_history(session_id: Optional[str] = Query(default=None)):
    state = get_app_state()
    if session_id:
        state.db.clear_chat_session(session_id)
        return {"message": f"Cleared messages for session {session_id}."}
    state.db.clear_all_chats()
    return {"message": "Cleared all chat sessions."}


@router.delete("/chat/sessions/{session_id}")
def delete_session(session_id: str):
    state = get_app_state()
    state.db.delete_chat_session(session_id)
    return {"message": f"Deleted session {session_id}."}
