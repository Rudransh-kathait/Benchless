"""Health check endpoint."""

from fastapi import APIRouter
import torch

from backend.services.state import get_app_state

router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health_check():
    state = get_app_state()
    return {
        "status": "ok",
        "service": "Benchless GPT Backend",
        "torch_version": torch.__version__,
        "device": str(state.device),
        "device_name": state.device_name,
        "cuda_available": state.cuda_available,
        "model_loaded": state.model is not None,
        "training_status": state.trainer.status,
    }
