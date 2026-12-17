"""Training pipeline, dataset upload/selection, metrics, Matplotlib plot, and SSE routes."""

from __future__ import annotations

import json
import queue
from typing import Generator, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.services.state import get_app_state
from backend.training.checkpoint import CheckpointError
from backend.training.dataset import DatasetError
from backend.training.train import TrainingRequest

router = APIRouter(prefix="/api", tags=["training"])


class StartTrainingPayload(BaseModel):
    dataset_name: str = Field(default="sample.txt", min_length=1)
    total_steps: int = Field(default=250, ge=1, le=50000)
    batch_size: int = Field(default=8, ge=1, le=128)
    learning_rate: float = Field(default=3e-3, gt=0.0, le=1.0)
    eval_interval: int = Field(default=25, ge=1, le=1000)
    save_interval: int = Field(default=50, ge=5, le=2000)
    seq_len: Optional[int] = Field(default=None, ge=8, le=2048)
    resume_from_checkpoint: bool = False
    checkpoint_name: str = Field(default="latest.pt", min_length=1)


class ResumeTrainingPayload(BaseModel):
    additional_steps: Optional[int] = Field(default=200, ge=1, le=50000)
    dataset_name: Optional[str] = None


@router.get("/datasets")
def list_datasets():
    state = get_app_state()
    return {"datasets": state.dataset_manager.list_datasets()}


@router.post("/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    state = get_app_state()
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing uploaded filename.")
    raw_bytes = await file.read()
    # Cap upload size at 10 MB for smooth local laptop execution.
    if len(raw_bytes) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Dataset file exceeds 10 MB limit. Use a smaller text corpus for local training.",
        )
    try:
        info = state.dataset_manager.save_uploaded_dataset(file.filename, raw_bytes)
        return {"message": f"Uploaded dataset '{info['name']}'.", "dataset": info}
    except DatasetError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/training/start")
def start_training(payload: StartTrainingPayload):
    state = get_app_state()
    # Validate dataset exists up front before launching background thread.
    try:
        state.dataset_manager.resolve_dataset_path(payload.dataset_name)
    except DatasetError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    req = TrainingRequest(
        dataset_name=payload.dataset_name,
        total_steps=payload.total_steps,
        batch_size=payload.batch_size,
        learning_rate=payload.learning_rate,
        eval_interval=payload.eval_interval,
        save_interval=payload.save_interval,
        seq_len=payload.seq_len,
        resume_from_checkpoint=payload.resume_from_checkpoint,
        checkpoint_name=payload.checkpoint_name,
    )
    try:
        status = state.trainer.start(req)
        return status
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/training/pause")
def pause_training():
    state = get_app_state()
    try:
        return state.trainer.pause()
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/training/resume")
def resume_training(payload: Optional[ResumeTrainingPayload] = None):
    state = get_app_state()
    try:
        return state.trainer.resume(
            additional_steps=payload.additional_steps if payload else 200,
            dataset_name=payload.dataset_name if payload else None,
        )
    except CheckpointError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/training/stop")
def stop_training():
    state = get_app_state()
    return state.trainer.stop()


@router.get("/training/status")
def get_training_status():
    state = get_app_state()
    return state.trainer.get_status()


@router.get("/training/metrics")
def get_training_metrics():
    state = get_app_state()
    return {
        "metrics": state.trainer.get_metrics(),
        "status": state.trainer.get_status(),
    }


@router.get("/training/runs")
def get_training_runs():
    state = get_app_state()
    return {"runs": state.db.list_training_runs()}


@router.get("/training/plot")
def get_training_plot():
    state = get_app_state()
    plot_path = state.trainer.plot_path
    if not plot_path.exists():
        metrics = state.trainer.get_metrics()
        if not metrics:
            raise HTTPException(
                status_code=404,
                detail="No training plot available yet. Run training first.",
            )
        state.trainer._generate_loss_plot(metrics)
    return FileResponse(plot_path, media_type="image/png", filename="training_loss.png")


@router.get("/training/stream")
def stream_training_updates():
    state = get_app_state()
    q = state.trainer.subscribe()

    def event_stream() -> Generator[str, None, None]:
        try:
            # Send immediate initial snapshot.
            initial = {
                "type": "snapshot",
                "status": state.trainer.get_status(),
                "metrics": state.trainer.get_metrics(),
            }
            yield f"data: {json.dumps(initial)}\n\n"
            while True:
                try:
                    event = q.get(timeout=5.0)
                    yield f"data: {json.dumps(event)}\n\n"
                except queue.Empty:
                    yield f"data: {json.dumps({'type': 'heartbeat', 'status': state.trainer.get_status()})}\n\n"
        finally:
            state.trainer.unsubscribe(q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
