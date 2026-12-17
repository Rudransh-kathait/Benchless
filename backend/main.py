"""FastAPI entry point for the Benchless GPT Language Model application."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.routes_chat import router as chat_router
from backend.api.routes_health import router as health_router
from backend.api.routes_model import router as model_router
from backend.api.routes_training import router as training_router
from backend.services.state import get_app_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize model, tokenizer, SQLite database, and training manager at startup.
    state = get_app_state()
    yield
    # Gracefully stop active training on server shutdown.
    if state.trainer.status in ("running", "paused"):
        state.trainer.stop()
    state.db.close()


app = FastAPI(
    title="Benchless GPT Language Model API",
    description="Decoder-only GPT Transformer training, checkpointing, inspection, and streaming inference API.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3001",
        "*",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(model_router)
app.include_router(chat_router)
app.include_router(training_router)


@app.get("/")
def root():
    return {
        "name": "Benchless GPT API",
        "docs": "/docs",
        "health": "/api/health",
    }
