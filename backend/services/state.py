"""Thread-safe application state managing the active GPT model, tokenizer, DB, and trainer."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import torch

from backend.database.db import DatabaseManager
from backend.model.config import GPTConfig
from backend.model.tokenizer import BPETokenizer
from backend.model.transformer import GPTModel
from backend.training.checkpoint import load_checkpoint
from backend.training.dataset import TextDatasetManager, clean_text
from backend.training.train import TrainingManager


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AppState:
    """Singleton state holder initialized at FastAPI startup."""

    def __init__(self, root_dir: Optional[Path] = None) -> None:
        self.root_dir = Path(root_dir) if root_dir else PROJECT_ROOT
        self.datasets_dir = self.root_dir / "datasets"
        self.checkpoints_dir = self.root_dir / "checkpoints"
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        self.lock = threading.RLock()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cuda_available = torch.cuda.is_available()
        self.device_name = (
            torch.cuda.get_device_name(0) if self.cuda_available else "CPU"
        )

        self.db = DatabaseManager(self.checkpoints_dir / "benchless.db")
        self.dataset_manager = TextDatasetManager(self.datasets_dir)

        self.config = GPTConfig()
        self.tokenizer = BPETokenizer(target_vocab_size=self.config.vocab_size)
        self.model: GPTModel
        self.training_step: int = 0
        self.checkpoint_path: Optional[str] = None

        self.generation_lock = threading.Lock()
        self.generation_abort_event = threading.Event()
        self.is_generating: bool = False

        self._initialize_model()
        self.trainer = TrainingManager(
            state=self,
            dataset_manager=self.dataset_manager,
            db=self.db,
            checkpoints_dir=self.checkpoints_dir,
        )

    def _initialize_model(self) -> None:
        latest_ckpt = self.checkpoints_dir / "latest.pt"
        if latest_ckpt.exists():
            try:
                model, tokenizer, payload = load_checkpoint(latest_ckpt, device=self.device)
                self.model = model
                self.tokenizer = tokenizer
                self.config = model.config
                self.training_step = int(payload.get("step", 0))
                self.checkpoint_path = str(latest_ckpt)
                return
            except Exception:
                pass

        # Bootstrap tokenizer on sample.txt if available so vocab is immediately meaningful.
        sample_path = self.datasets_dir / "sample.txt"
        if sample_path.exists():
            try:
                text = clean_text(sample_path.read_text(encoding="utf-8"))
                self.tokenizer.train(text, target_vocab_size=self.config.vocab_size)
            except Exception:
                pass

        self.config.vocab_size = self.tokenizer.vocab_size
        self.model = GPTModel(self.config).to(self.device)
        self.training_step = 0
        self.checkpoint_path = None

    def reinitialize_model(self, new_config: GPTConfig, dataset_name: Optional[str] = "sample.txt") -> None:
        with self.lock:
            if self.trainer.status in ("running", "paused"):
                raise RuntimeError("Cannot reconfigure model while training is active.")

            tokenizer = BPETokenizer(target_vocab_size=new_config.vocab_size)
            if dataset_name:
                try:
                    path = self.dataset_manager.resolve_dataset_path(dataset_name)
                    text = clean_text(path.read_text(encoding="utf-8"))
                    tokenizer.train(text, target_vocab_size=new_config.vocab_size)
                except Exception:
                    pass

            new_config.vocab_size = tokenizer.vocab_size
            model = GPTModel(new_config).to(self.device)
            self.config = new_config
            self.tokenizer = tokenizer
            self.model = model
            self.training_step = 0
            self.checkpoint_path = None

            self.db.upsert_model_metadata(
                name="Benchless GPT",
                checkpoint_path=None,
                num_params=model.count_parameters()["total_parameters"],
                vocab_size=new_config.vocab_size,
                embed_dim=new_config.embed_dim,
                num_layers=new_config.num_layers,
                num_heads=new_config.num_heads,
                max_seq_len=new_config.max_seq_len,
                training_step=0,
            )


_app_state: Optional[AppState] = None
_state_init_lock = threading.Lock()


def get_app_state() -> AppState:
    global _app_state
    if _app_state is None:
        with _state_init_lock:
            if _app_state is None:
                _app_state = AppState()
    return _app_state
