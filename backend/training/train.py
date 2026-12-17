"""Background GPT training pipeline with pause/resume/stop, SSE streaming, and Matplotlib plots."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from backend.database.db import DatabaseManager
from backend.model.config import GPTConfig
from backend.model.tokenizer import BPETokenizer
from backend.model.transformer import GPTModel
from backend.training.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from backend.training.dataset import DatasetError, PreparedDataset, TextDatasetManager


@dataclass
class TrainingRequest:
    dataset_name: str = "sample.txt"
    total_steps: int = 250
    batch_size: int = 8
    learning_rate: float = 3e-3
    eval_interval: int = 25
    save_interval: int = 50
    seq_len: Optional[int] = None
    resume_from_checkpoint: bool = False
    checkpoint_name: str = "latest.pt"


class TrainingManager:
    """Manages single-active-job GPT training on CPU or CUDA with live telemetry."""

    def __init__(
        self,
        state: Any,
        dataset_manager: TextDatasetManager,
        db: DatabaseManager,
        checkpoints_dir: str | Path,
    ) -> None:
        self.state = state
        self.dataset_manager = dataset_manager
        self.db = db
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.plot_path = self.checkpoints_dir / "training_loss.png"

        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._pause_event = threading.Event()
        self._pause_event.set()  # Set means NOT paused.
        self._stop_event = threading.Event()

        self.status: str = "idle"  # idle | running | paused | completed | stopped | error
        self.error_message: Optional[str] = None
        self.run_id: Optional[str] = None
        self.dataset_name: Optional[str] = None
        self.current_step: int = 0
        self.target_end_step: int = 0
        self.total_steps_requested: int = 0
        self.steps_completed_in_run: int = 0
        self.train_loss: Optional[float] = None
        self.val_loss: Optional[float] = None
        self.tokens_per_sec: float = 0.0
        self.eta_seconds: Optional[float] = None
        self.started_at_monotonic: Optional[float] = None
        self.metrics_history: List[Dict[str, Any]] = []
        self.logs: Deque[str] = deque(maxlen=250)

        self._subscribers: List[queue.Queue] = []

    def _append_log(self, message: str) -> None:
        timestamp = time.strftime("%H:%M:%S")
        entry = f"[{timestamp}] {message}"
        with self._lock:
            self.logs.append(entry)
        self._broadcast({"type": "log", "log": entry})

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=100)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def _broadcast(self, event: Dict[str, Any]) -> None:
        with self._lock:
            dead: List[queue.Queue] = []
            for q in self._subscribers:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(event)
                    except queue.Empty:
                        dead.append(q)
            for q in dead:
                if q in self._subscribers:
                    self._subscribers.remove(q)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            progress = 0.0
            if self.total_steps_requested > 0:
                progress = min(100.0, (self.steps_completed_in_run / self.total_steps_requested) * 100.0)
            elapsed = 0.0
            if self.started_at_monotonic is not None and self.status in ("running", "paused"):
                elapsed = time.monotonic() - self.started_at_monotonic
            return {
                "status": self.status,
                "error_message": self.error_message,
                "run_id": self.run_id,
                "dataset_name": self.dataset_name,
                "current_step": self.current_step,
                "total_steps": self.total_steps_requested,
                "steps_completed": self.steps_completed_in_run,
                "progress_percent": round(progress, 2),
                "train_loss": self.train_loss,
                "val_loss": self.val_loss,
                "tokens_per_sec": round(self.tokens_per_sec, 1),
                "elapsed_seconds": round(elapsed, 1),
                "eta_seconds": round(self.eta_seconds, 1) if self.eta_seconds is not None else None,
                "device": str(self.state.device),
                "logs": list(self.logs),
            }

    def get_metrics(self) -> List[Dict[str, Any]]:
        with self._lock:
            if self.metrics_history:
                return list(self.metrics_history)
        return self.db.get_training_metrics()

    def start(self, req: TrainingRequest) -> Dict[str, Any]:
        with self._lock:
            if self.status in ("running", "paused") and self._thread and self._thread.is_alive():
                raise RuntimeError(
                    "A training job is already active. Please pause or stop it before starting a new one."
                )

            if req.total_steps < 1 or req.total_steps > 50000:
                raise ValueError("total_steps must be between 1 and 50000.")
            if req.batch_size < 1 or req.batch_size > 128:
                raise ValueError("batch_size must be between 1 and 128.")
            if req.learning_rate <= 0:
                raise ValueError("learning_rate must be > 0.")

            self._stop_event.clear()
            self._pause_event.set()
            self.error_message = None
            self.status = "running"
            self.dataset_name = req.dataset_name
            self.total_steps_requested = req.total_steps
            self.steps_completed_in_run = 0
            self.eta_seconds = None
            self.started_at_monotonic = time.monotonic()
            self.logs.clear()

        self._thread = threading.Thread(
            target=self._run_loop,
            args=(req,),
            name="benchless-trainer",
            daemon=True,
        )
        self._thread.start()
        return self.get_status()

    def pause(self) -> Dict[str, Any]:
        with self._lock:
            if self.status != "running":
                raise RuntimeError(f"Cannot pause training while status is '{self.status}'.")
            self._pause_event.clear()
            self.status = "paused"
        self._append_log("Training paused by user.")
        self._broadcast({"type": "status", "data": self.get_status()})
        return self.get_status()

    def resume(self, additional_steps: Optional[int] = None, dataset_name: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if self.status == "paused":
                self._pause_event.set()
                self.status = "running"
                self._append_log("Training resumed from pause.")
                self._broadcast({"type": "status", "data": self.get_status()})
                return self.get_status()

        # Otherwise resume from latest checkpoint on disk.
        ckpt_path = self.checkpoints_dir / "latest.pt"
        if not ckpt_path.exists():
            raise CheckpointError("No checkpoint found on disk to resume from.")
        req = TrainingRequest(
            dataset_name=dataset_name or self.dataset_name or "sample.txt",
            total_steps=additional_steps or 200,
            resume_from_checkpoint=True,
            checkpoint_name="latest.pt",
        )
        return self.start(req)

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            if self.status not in ("running", "paused"):
                return self.get_status()
            self._stop_event.set()
            self._pause_event.set()  # Unblock if currently paused.
        self._append_log("Stop requested; finishing current step and saving checkpoint...")
        return self.get_status()

    @torch.no_grad()
    def _estimate_val_loss(
        self,
        model: GPTModel,
        prepared: PreparedDataset,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        eval_iters: int = 5,
    ) -> float:
        model.eval()
        losses: List[float] = []
        for _ in range(eval_iters):
            xb, yb = prepared.get_batch("val", batch_size=batch_size, seq_len=seq_len, device=device)
            _, loss, _ = model(xb, yb)
            if loss is not None:
                losses.append(float(loss.item()))
        model.train()
        return sum(losses) / max(1, len(losses))

    def _generate_loss_plot(self, metrics: List[Dict[str, Any]]) -> None:
        if not metrics:
            return
        steps = [m["step"] for m in metrics]
        train_losses = [m["train_loss"] for m in metrics]
        val_points = [(m["step"], m["val_loss"]) for m in metrics if m.get("val_loss") is not None]

        fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=120)
        ax.plot(steps, train_losses, label="Train Loss", color="#6366f1", linewidth=2.0)
        if val_points:
            v_steps, v_vals = zip(*val_points)
            ax.plot(v_steps, v_vals, label="Validation Loss", color="#10b981", linewidth=2.0, marker="o", markersize=4)
        ax.set_title("Benchless GPT Training & Validation Loss", fontsize=12, fontweight="bold")
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()
        fig.tight_layout()
        tmp_img = self.plot_path.with_suffix(".png.tmp")
        fig.savefig(tmp_img, format="png")
        plt.close(fig)
        tmp_img.replace(self.plot_path)

    def _run_loop(self, req: TrainingRequest) -> None:
        device = self.state.device
        run_id: Optional[str] = None
        optimizer: Optional[torch.optim.Optimizer] = None
        train_losses_ckpt: List[float] = []
        val_losses_ckpt: List[float] = []

        try:
            self._append_log(f"Preparing dataset '{req.dataset_name}' on device '{device}'...")

            if req.resume_from_checkpoint:
                ckpt_path = self.checkpoints_dir / Path(req.checkpoint_name).name
                model, tokenizer, payload = load_checkpoint(ckpt_path, device=device)
                start_step = int(payload.get("step", 0))
                train_losses_ckpt = list(payload.get("train_losses", []))
                val_losses_ckpt = list(payload.get("val_losses", []))
                prepared = self.dataset_manager.load_and_prepare(
                    req.dataset_name,
                    tokenizer=tokenizer,
                    retrain_tokenizer=False,
                )
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=req.learning_rate or model.config.learning_rate,
                    weight_decay=0.01,
                )
                if payload.get("optimizer_state_dict"):
                    try:
                        optimizer.load_state_dict(payload["optimizer_state_dict"])
                    except Exception:
                        self._append_log("Note: Optimizer state reset due to parameter/LR change.")
                with self.state.lock:
                    self.state.model = model
                    self.state.tokenizer = tokenizer
                    self.state.config = model.config
                    self.state.training_step = start_step
                    self.state.checkpoint_path = str(ckpt_path)
                self._append_log(f"Resumed checkpoint '{ckpt_path.name}' from step {start_step}.")
            else:
                with self.state.lock:
                    base_config = GPTConfig.from_dict(self.state.config.to_dict())
                    base_config.learning_rate = req.learning_rate
                    tokenizer = BPETokenizer(target_vocab_size=base_config.vocab_size)

                prepared = self.dataset_manager.load_and_prepare(
                    req.dataset_name,
                    tokenizer=tokenizer,
                    retrain_tokenizer=True,
                    target_vocab_size=base_config.vocab_size,
                )
                # Align model vocab size to actual tokenizer vocab size.
                base_config.vocab_size = tokenizer.vocab_size
                model = GPTModel(base_config).to(device)
                start_step = 0
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=req.learning_rate,
                    weight_decay=0.01,
                )
                with self.state.lock:
                    self.state.model = model
                    self.state.tokenizer = tokenizer
                    self.state.config = base_config
                    self.state.training_step = 0
                    self.state.checkpoint_path = None
                self._append_log(
                    f"Initialized GPTModel ({model.count_parameters()['total_parameters']:,} params, vocab={tokenizer.vocab_size})."
                )

            effective_seq_len = min(
                req.seq_len or model.config.max_seq_len,
                model.config.max_seq_len,
                max(8, len(prepared.train_data) - 1),
            )
            self._append_log(
                f"Dataset ready: {prepared.total_tokens:,} tokens (train={len(prepared.train_data):,}, val={len(prepared.val_data):,}), seq_len={effective_seq_len}."
            )

            with self._lock:
                self.current_step = start_step
                self.target_end_step = start_step + req.total_steps
                self.metrics_history = []

            run_id = self.db.create_training_run(
                dataset_name=req.dataset_name,
                config=model.config.to_dict(),
                total_steps=req.total_steps,
                device=str(device),
                initial_step=start_step,
            )
            with self._lock:
                self.run_id = run_id

            self.db.upsert_model_metadata(
                name="Benchless GPT",
                checkpoint_path=self.state.checkpoint_path,
                num_params=model.count_parameters()["total_parameters"],
                vocab_size=model.config.vocab_size,
                embed_dim=model.config.embed_dim,
                num_layers=model.config.num_layers,
                num_heads=model.config.num_heads,
                max_seq_len=model.config.max_seq_len,
                training_step=start_step,
            )

            model.train()
            step_times: Deque[float] = deque(maxlen=25)
            log_every = 1 if req.total_steps <= 40 else 5
            eval_interval = max(1, req.eval_interval)
            save_interval = max(5, req.save_interval)

            for i in range(1, req.total_steps + 1):
                # Support Pause cleanly.
                while not self._pause_event.is_set():
                    if self._stop_event.is_set():
                        break
                    time.sleep(0.15)

                if self._stop_event.is_set():
                    break

                t0 = time.perf_counter()
                xb, yb = prepared.get_batch(
                    "train",
                    batch_size=req.batch_size,
                    seq_len=effective_seq_len,
                    device=device,
                )
                optimizer.zero_grad(set_to_none=True)
                _, loss, _ = model(xb, yb)
                if loss is None:
                    raise RuntimeError("Model returned None loss during training.")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                dt = time.perf_counter() - t0
                step_times.append(dt)

                global_step = start_step + i
                train_loss_val = float(loss.item())
                train_losses_ckpt.append(train_loss_val)

                val_loss_val: Optional[float] = None
                if i == 1 or i % eval_interval == 0 or i == req.total_steps:
                    val_loss_val = self._estimate_val_loss(
                        model,
                        prepared,
                        batch_size=req.batch_size,
                        seq_len=effective_seq_len,
                        device=device,
                    )
                    val_losses_ckpt.append(val_loss_val)

                avg_dt = sum(step_times) / len(step_times)
                remaining_steps = req.total_steps - i
                tokens_this_step = req.batch_size * effective_seq_len
                tps = tokens_this_step / max(dt, 1e-6)

                with self._lock:
                    self.current_step = global_step
                    self.steps_completed_in_run = i
                    self.train_loss = round(train_loss_val, 4)
                    if val_loss_val is not None:
                        self.val_loss = round(val_loss_val, 4)
                    self.tokens_per_sec = tps
                    self.eta_seconds = avg_dt * remaining_steps
                with self.state.lock:
                    self.state.training_step = global_step

                if i == 1 or i % log_every == 0 or val_loss_val is not None or i == req.total_steps:
                    metric_point = {
                        "step": global_step,
                        "train_loss": round(train_loss_val, 4),
                        "val_loss": round(val_loss_val, 4) if val_loss_val is not None else None,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "step_time_ms": round(dt * 1000.0, 2),
                    }
                    with self._lock:
                        self.metrics_history.append(metric_point)
                    self.db.log_training_metric(
                        run_id=run_id,
                        step=global_step,
                        train_loss=metric_point["train_loss"],
                        val_loss=metric_point["val_loss"],
                        lr=metric_point["lr"],
                        step_time_ms=metric_point["step_time_ms"],
                    )
                    self._broadcast({"type": "metric", "metric": metric_point, "status": self.get_status()})

                if val_loss_val is not None:
                    self._append_log(
                        f"Step {global_step} ({i}/{req.total_steps}) | train_loss={train_loss_val:.4f} | val_loss={val_loss_val:.4f} | {tps:.0f} tok/s"
                    )

                if i % save_interval == 0:
                    ckpt_file = self.checkpoints_dir / Path(req.checkpoint_name).name
                    save_checkpoint(
                        ckpt_file,
                        model=model,
                        tokenizer=tokenizer,
                        step=global_step,
                        optimizer=optimizer,
                        train_losses=train_losses_ckpt,
                        val_losses=val_losses_ckpt,
                        dataset_name=req.dataset_name,
                    )
                    with self.state.lock:
                        self.state.checkpoint_path = str(ckpt_file)
                    self._generate_loss_plot(self.metrics_history)

            # Finalize run (completed or stopped).
            final_status = "stopped" if self._stop_event.is_set() else "completed"
            ckpt_file = self.checkpoints_dir / Path(req.checkpoint_name).name
            save_checkpoint(
                ckpt_file,
                model=model,
                tokenizer=tokenizer,
                step=self.current_step,
                optimizer=optimizer,
                train_losses=train_losses_ckpt,
                val_losses=val_losses_ckpt,
                dataset_name=req.dataset_name,
            )
            with self.state.lock:
                self.state.checkpoint_path = str(ckpt_file)
            self._generate_loss_plot(self.metrics_history)

            self.db.upsert_model_metadata(
                name="Benchless GPT",
                checkpoint_path=str(ckpt_file),
                num_params=model.count_parameters()["total_parameters"],
                vocab_size=model.config.vocab_size,
                embed_dim=model.config.embed_dim,
                num_layers=model.config.num_layers,
                num_heads=model.config.num_heads,
                max_seq_len=model.config.max_seq_len,
                training_step=self.current_step,
            )

            with self._lock:
                self.status = final_status
                self.eta_seconds = 0.0

            if run_id:
                self.db.finish_training_run(
                    run_id=run_id,
                    status=final_status,
                    current_step=self.current_step,
                    final_train_loss=self.train_loss,
                    final_val_loss=self.val_loss,
                )

            self._append_log(
                f"Training {final_status} at step {self.current_step}. Checkpoint saved to '{ckpt_file.name}'."
            )
            self._broadcast({"type": "done", "status": self.get_status()})

        except (DatasetError, CheckpointError, ValueError) as exc:
            self._handle_training_error(run_id, str(exc))
        except RuntimeError as exc:
            msg = str(exc)
            if "out of memory" in msg.lower():
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                msg = (
                    "Insufficient memory during training. Try lowering batch_size, "
                    "max_seq_len, or embed_dim on the Model Dashboard."
                )
            self._handle_training_error(run_id, msg)
        except Exception as exc:
            self._handle_training_error(run_id, f"Unexpected training error: {exc}")

    def _handle_training_error(self, run_id: Optional[str], message: str) -> None:
        with self._lock:
            self.status = "error"
            self.error_message = message
            self.eta_seconds = None
        if run_id:
            self.db.finish_training_run(
                run_id=run_id,
                status="error",
                current_step=self.current_step,
                final_train_loss=self.train_loss,
                final_val_loss=self.val_loss,
            )
        self._append_log(f"ERROR: {message}")
        self._broadcast({"type": "error", "error": message, "status": self.get_status()})
