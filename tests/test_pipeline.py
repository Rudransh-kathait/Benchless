"""End-to-end verification tests for Benchless GPT architecture, training, checkpoints, inference, and FastAPI."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from backend.main import app
from backend.model.config import GPTConfig
from backend.model.tokenizer import BPETokenizer
from backend.model.transformer import GPTModel
from backend.training.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from backend.training.dataset import DatasetError, TextDatasetManager
from backend.inference.generate import GenerationConfig, generate_text, stream_generate


def test_tokenizer_train_encode_decode():
    sample = "Hello world! <|user|> What is attention? <|assistant|> Attention connects tokens."
    tok = BPETokenizer(target_vocab_size=200)
    tok.train(sample * 5)
    ids = tok.encode("<|user|> Hello world!")
    decoded = tok.decode(ids)
    assert "<|user|>" in decoded
    assert "Hello world!" in decoded
    assert tok.vocab_size >= 100


def test_model_init_forward_loss_and_step():
    cfg = GPTConfig(vocab_size=160, embed_dim=64, num_heads=4, num_layers=2, max_seq_len=32, dropout=0.0)
    model = GPTModel(cfg)
    params = model.count_parameters()
    assert params["total_parameters"] > 0

    xb = torch.randint(0, cfg.vocab_size, (2, 16))
    yb = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss, attentions = model(xb, yb, return_attention=True)

    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and loss.item() > 0
    assert attentions is not None and len(attentions) == 2
    assert attentions[0].shape == (2, cfg.num_heads, 16, 16)

    # Verify causal mask (upper triangle attention weights == 0)
    attn_0 = attentions[0][0, 0]
    assert torch.allclose(torch.triu(attn_0, diagonal=1), torch.zeros_like(torch.triu(attn_0, diagonal=1)))

    # One optimization step
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    initial_loss = loss.item()
    for _ in range(5):
        opt.zero_grad()
        _, step_loss, _ = model(xb, yb)
        assert step_loss is not None
        step_loss.backward()
        opt.step()
    _, after_loss, _ = model(xb, yb)
    assert after_loss is not None
    assert after_loss.item() < initial_loss


def test_checkpoint_save_and_load(tmp_path: Path):
    cfg = GPTConfig(vocab_size=140, embed_dim=64, num_heads=4, num_layers=2, max_seq_len=32)
    tok = BPETokenizer(target_vocab_size=140)
    tok.train("Benchless Transformer checkpoint test corpus. " * 10)
    cfg.vocab_size = tok.vocab_size

    model = GPTModel(cfg)
    ckpt_file = tmp_path / "test_ckpt.pt"
    save_checkpoint(ckpt_file, model=model, tokenizer=tok, step=42, dataset_name="sample.txt")
    assert ckpt_file.exists()

    loaded_model, loaded_tok, payload = load_checkpoint(ckpt_file, device=torch.device("cpu"))
    assert payload["step"] == 42
    assert loaded_tok.vocab_size == tok.vocab_size
    for k, v in model.state_dict().items():
        assert torch.allclose(v, loaded_model.state_dict()[k])

    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path / "missing.pt", device=torch.device("cpu"))


def test_dataset_validation_empty_and_small(tmp_path: Path):
    dm = TextDatasetManager(tmp_path)
    with pytest.raises(DatasetError):
        dm.save_uploaded_dataset("empty.txt", b"")
    with pytest.raises(DatasetError):
        dm.save_uploaded_dataset("tiny.txt", b"too short")
    with pytest.raises(DatasetError):
        dm.save_uploaded_dataset("bad.csv", b"a,b,c\n" * 20)


def test_text_generation_and_abort():
    tok = BPETokenizer(target_vocab_size=160)
    tok.train("Hello world! Benchless generates real tokens. " * 15)
    cfg = GPTConfig(vocab_size=tok.vocab_size, embed_dim=64, num_heads=4, num_layers=2, max_seq_len=32)
    model = GPTModel(cfg)

    res = generate_text(
        model=model,
        tokenizer=tok,
        prompt="Hello",
        config=GenerationConfig(max_new_tokens=15, temperature=0.8, top_k=20, top_p=0.9),
        device=torch.device("cpu"),
    )
    assert res["tokens_generated"] > 0
    assert isinstance(res["text"], str)

    abort = threading.Event()
    abort.set()
    chunks = list(
        stream_generate(
            model=model,
            tokenizer=tok,
            prompt="Hello",
            config=GenerationConfig(max_new_tokens=15),
            device=torch.device("cpu"),
            abort_event=abort,
        )
    )
    assert chunks[-1]["stopped"] is True
    assert chunks[-1]["tokens_generated"] == 0


def test_fastapi_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import shutil
    import backend.services.state as state_mod

    (tmp_path / "datasets").mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path("datasets/sample.txt"), tmp_path / "datasets" / "sample.txt")
    isolated_state = state_mod.AppState(root_dir=tmp_path)
    monkeypatch.setattr(state_mod, "_app_state", isolated_state)

    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

        info = client.get("/api/model/info")
        assert info.status_code == 200
        assert info.json()["num_parameters"] > 0
        assert info.json()["model_class"] == "GPTModel"
        assert info.json()["status"] == "untrained"

        # Untrained model must refuse chat with the exact required message (no mock/fallback).
        untrained_chat = client.post("/api/chat", json={"prompt": "Hello! Who are you?", "max_new_tokens": 10})
        assert untrained_chat.status_code == 400
        assert (
            untrained_chat.json()["detail"]
            == "No trained model available. Please train the model before starting a conversation."
        )

        untrained_stream = client.post("/api/chat/stream", json={"prompt": "Hello!", "max_new_tokens": 10})
        assert untrained_stream.status_code == 400
        assert (
            untrained_stream.json()["detail"]
            == "No trained model available. Please train the model before starting a conversation."
        )

        datasets = client.get("/api/datasets")
        assert datasets.status_code == 200
        assert any(d["name"] == "sample.txt" for d in datasets.json()["datasets"])

        inspect_res = client.post("/api/model/inspect", json={"text": "What is attention?"})
        assert inspect_res.status_code == 200
        assert len(inspect_res.json()["top_predictions"]) > 0

        # Train for 10 steps and verify checkpoint creation + real GPTModel inference.
        train_res = client.post(
            "/api/training/start",
            json={"dataset_name": "sample.txt", "total_steps": 10, "batch_size": 4, "eval_interval": 5},
        )
        assert train_res.status_code == 200

        for _ in range(40):
            st = client.get("/api/training/status").json()
            if st["status"] in ("completed", "error", "stopped"):
                break
            time.sleep(0.25)

        st = client.get("/api/training/status").json()
        assert st["status"] == "completed"
        assert st["current_step"] >= 10
        assert (tmp_path / "checkpoints" / "latest.pt").exists()

        plot_res = client.get("/api/training/plot")
        assert plot_res.status_code == 200
        assert plot_res.headers["content-type"] == "image/png"

        # Spy on GPTModel.forward to prove chat inference invokes our PyTorch Transformer directly.
        forward_calls = {"count": 0}
        orig_forward = GPTModel.forward

        def spied_forward(self, *args, **kwargs):
            forward_calls["count"] += 1
            return orig_forward(self, *args, **kwargs)

        monkeypatch.setattr(GPTModel, "forward", spied_forward)

        chat_res = client.post("/api/chat", json={"prompt": "Hello! Who are you?", "max_new_tokens": 12})
        assert chat_res.status_code == 200
        chat_json = chat_res.json()
        assert chat_json["model_class"] == "GPTModel"
        assert chat_json["checkpoint_file"] == "latest.pt"
        assert chat_json["tokens_generated"] >= 1
        assert forward_calls["count"] >= 1

        calls_before_stream = forward_calls["count"]
        stream_res = client.post("/api/chat/stream", json={"prompt": "What is a Transformer?", "max_new_tokens": 8})
        assert stream_res.status_code == 200
        assert '"type": "done"' in stream_res.text
        assert forward_calls["count"] > calls_before_stream

        hist_res = client.get("/api/chat/history")
        assert hist_res.status_code == 200
        assert len(hist_res.json()["sessions"]) >= 1
