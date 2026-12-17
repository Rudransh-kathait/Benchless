# Benchless — GPT-like Decoder-Only Transformer Language Model

**Benchless** is a complete, locally runnable, beginner-friendly implementation of a GPT-style decoder-only Transformer built from scratch using **PyTorch**, **FastAPI**, **SQLite**, and **Next.js + TypeScript + Tailwind CSS**.

It runs smoothly on a standard laptop CPU (with automatic CUDA GPU acceleration when available) and requires **no external LLM API keys** or large model downloads.

---

## Features

- **Real Decoder-Only GPT Architecture (PyTorch)**:
  - Custom Byte Pair Encoding (**BPE**) subword tokenizer with special chat & control tokens (`<pad>`, `<bos>`, `<eos>`, `<unk>`, `<|user|>`, `<|assistant|>`)
  - Token Embeddings & Learned Positional Embeddings (with Weight Tying to LM Head)
  - Causal Scaled Dot-Product Attention & Masked Multi-Head Self-Attention
  - Pre-LN Transformer Blocks (`LayerNorm` + Residual Connections + GELU Feed-Forward Network)
  - Cross-Entropy next-token prediction loss
- **Complete Training Studio**:
  - Built-in `datasets/sample.txt` and `datasets/tiny_stories_sample.txt` for instant offline training
  - Upload custom `.txt` corpora with automatic cleaning, validation, and 90/10 train/validation splitting
  - Mini-batch training with `AdamW`, gradient clipping, live ETA, and single-job lock protection
  - Start, Pause, Resume (from memory or `latest.pt` checkpoint), and Stop controls
  - Real-time **Server-Sent Events (SSE)** metrics streaming to interactive **Recharts** graphs + backend **Matplotlib** PNG loss plot export
- **Streaming Inference Engine & Chat Interface**:
  - Token-by-token SSE streaming with immediate **Stop Generation** cancellation
  - Adjustable `max_new_tokens`, `temperature`, `top_k`, `top_p` (nucleus), and `repetition_penalty`
  - Persistent SQLite chat sessions & history, copy response, light/dark theme toggle
- **Model Dashboard & Checkpoint Manager**:
  - Live parameter count, vocabulary size, device status (`CPU` / `CUDA`), and training state
  - Configurable presets (*Nano*, *Lite Default*, *Balanced*) and custom hyperparameter initialization
  - Save and load `.pt` checkpoints (preserving weights, optimizer state, config, and tokenizer vocabulary)
- **Interactive Architecture Explorer**:
  - Clickable 10-stage GPT pipeline diagram with live tensor shapes and equations
  - **Live Forward-Pass Inspector**: inspect real BPE tokens, causal self-attention heatmaps, and top-6 Softmax next-token probabilities

---

## Transformer Architecture & Module Guide

Benchless implements the autoregressive decoder-only Transformer pipeline:

```text
Input Text
  → Tokenization (BPETokenizer)
  → Token Embedding + Positional Embedding
  → N × Transformer Blocks:
      [ LayerNorm → Masked Multi-Head Attention → Residual Add ]
      [ LayerNorm → Feed-Forward Network (GELU) → Residual Add ]
  → Final LayerNorm → Linear Language Modeling Head
  → Softmax Next-Token Prediction → Generated Text
```

### Beginner-Friendly Module Walkthrough

| Module | Role |
| :--- | :--- |
| `backend/model/config.py` | Defines `GPTConfig` (embedding dimension, heads, layers, context length, vocab size, dropout, learning rate) and validates invariants like `embed_dim % num_heads == 0`. |
| `backend/model/tokenizer.py` | Implements `BPETokenizer` in pure Python: learns frequent subword merges from any text file and converts strings ↔ token IDs. |
| `backend/model/attention.py` | Implements `ScaledDotProductAttention` (with a lower-triangular causal mask so tokens only attend to earlier positions) and `CausalMultiHeadSelfAttention`. |
| `backend/model/transformer.py` | Combines `TokenEmbedding`, `PositionalEmbedding`, `FeedForward`, `TransformerBlock`, and weight-tied `lm_head` into `GPTModel`. |
| `backend/training/dataset.py` | Cleans UTF-8 `.txt` corpora, prevents crashes on empty/tiny datasets, builds train/validation splits, and slices mini-batches on demand. |
| `backend/training/checkpoint.py` | Saves and loads `.pt` checkpoints containing model weights, optimizer state, `GPTConfig`, and `BPETokenizer`. |
| `backend/training/train.py` | Runs the background `AdamW` training loop, evaluates validation loss, generates Matplotlib PNG curves, and broadcasts live SSE metrics. |
| `backend/inference/generate.py` | Runs `model.eval()` under `torch.no_grad()`, applies repetition penalty, temperature, top-k, and top-p filtering, and streams tokens until `<eos>` or user abort. |
| `backend/database/db.py` | Thread-safe SQLite storage (`checkpoints/benchless.db`) for chat sessions, messages, model metadata, and training metrics. |
| `backend/main.py` & `backend/api/` | FastAPI application exposing REST and SSE endpoints with CORS and error handling. |

---

## Installation & Setup

### Prerequisites
- **Python 3.11+** (tested on Python 3.14)
- **Node.js 20+** and **npm**

### Windows Setup (Automated)

1. Run the setup script to create `.venv`, install PyTorch & FastAPI, and install Next.js dependencies:
   ```bat
   scripts\setup.bat
   ```
2. Launch both Backend and Frontend:
   ```bat
   scripts\start.bat
   ```
3. Open **http://localhost:3000** in your browser.

### Linux / macOS Setup

```bash
chmod +x scripts/setup.sh scripts/start.sh
./scripts/setup.sh
./scripts/start.sh
```

### Manual Execution

**Backend (from project root):**
```bash
# Activate .venv first (Windows: .venv\Scripts\activate | Linux/macOS: source .venv/bin/activate)
python -m uvicorn backend.main:app --reload --port 8000
```

**Frontend (in a second terminal):**
```bash
cd frontend
npm run dev
```

*(Optional)* Set `NEXT_PUBLIC_API_URL` in `frontend/.env.local` if you run the backend on a non-default host/port (defaults to `http://127.0.0.1:8000`).

---

## Dataset, Training & Generation Guide

### 1. Datasets
- Place UTF-8 `.txt` files in `datasets/` or upload them directly from the **Training Studio** page.
- Conversational corpora can use `<|user|>` and `<|assistant|>` turn markers (see `datasets/sample.txt`). Plain prose works seamlessly too (see `datasets/tiny_stories_sample.txt`).

### 2. Training a Model
1. Open **Training Studio** (`/training`).
2. Select `sample.txt` (or upload your own `.txt` corpus).
3. Recommended CPU starter settings: `250` steps, batch size `8`, learning rate `0.003`, sequence length `128`.
4. Click **Start Training** and monitor live loss curves, validation loss, throughput, ETA, and logs.
5. When finished, `checkpoints/latest.pt` and `checkpoints/training_loss.png` are automatically saved.

### 3. Generating Text & Chatting
1. Open **Chat & Generate** (`/`).
2. Send a prompt such as *"What is a Transformer?"* or *"Explain self-attention simply."*
3. Click **Sampling** to tune `Temperature`, `Top-K`, `Top-P`, `Repetition Penalty`, or switch between **Chat Turns** and **Raw Completion** modes.
4. Use **Stop** at any time to halt generation immediately.

---

## API Documentation

Interactive Swagger docs are available at **`http://127.0.0.1:8000/docs`** when running.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend status, PyTorch version, CPU/CUDA device detection |
| `GET` | `/api/model/info` | Active model parameters, vocab size, architecture config, presets |
| `POST` | `/api/model/config` | Re-initialize model with custom hyperparameters |
| `GET` | `/api/model/checkpoints` | List saved `.pt` checkpoints |
| `POST` | `/api/model/save` | Save current model checkpoint |
| `POST` | `/api/model/load` | Load a saved checkpoint |
| `POST` | `/api/model/inspect` | Run live forward pass returning tokens, attention weights & top predictions |
| `POST` | `/api/chat` | Non-streaming chat completion (persisted in SQLite) |
| `POST` | `/api/chat/stream` | SSE token-by-token streaming chat completion |
| `POST` | `/api/chat/stop` | Abort active token generation |
| `POST` | `/api/generate` | Raw prompt completion (JSON or SSE stream) |
| `GET` | `/api/chat/history` | List chat sessions and messages |
| `DELETE` | `/api/chat/history` | Clear session messages or all chats |
| `GET` / `POST` | `/api/datasets` & `/api/datasets/upload` | List or upload `.txt` training corpora |
| `POST` | `/api/training/start` | Start background training job |
| `POST` | `/api/training/pause` | Pause active training |
| `POST` | `/api/training/resume` | Resume paused run or `latest.pt` checkpoint |
| `POST` | `/api/training/stop` | Stop training and save checkpoint |
| `GET` | `/api/training/status` | Current training status, ETA, and logs |
| `GET` | `/api/training/metrics` | Step-by-step train/validation loss history |
| `GET` | `/api/training/stream` | SSE stream of live training metrics and logs |
| `GET` | `/api/training/plot` | Matplotlib PNG image of training vs. validation loss |

---

## Troubleshooting

- **Backend offline in UI**: Ensure FastAPI is running on port `8000` (`python -m uvicorn backend.main:app --reload --port 8000`).
- **Port conflict (`8000` or `3000` in use)**: Stop the conflicting process or start uvicorn/next on an alternate port (and set `NEXT_PUBLIC_API_URL` accordingly).
- **Empty or too-small dataset error**: Uploaded `.txt` files must be valid UTF-8 with at least 40 characters and 16 tokens.
- **Out of memory on low-RAM laptops**: Lower `batch_size` (e.g., `4`), `max_seq_len` (e.g., `64` or `96`), or choose the **Nano** preset on the Model Dashboard.

---

## Limitations

- **Model Scale**: Designed for educational clarity and smooth laptop CPU execution (~100K–1M parameters). It learns patterns from your dataset rather than holding general world knowledge like multi-billion-parameter LLMs.
- **Context Length**: Default context window is 128 tokens to keep self-attention $O(T^2)$ fast on CPU.
- **Single Active Trainer**: Only one training job runs at a time to protect laptop CPU/RAM resources.

---

## Screenshots

> Start the app (`scripts\start.bat`) and visit `http://localhost:3000` to explore:
> - **Chat & Generate** (`/`) — Streaming GPT chat, sampling controls, and persistent SQLite history
> - **Model Dashboard** (`/dashboard`) — Hyperparameter presets and checkpoint save/load
> - **Training Studio** (`/training`) — Live Recharts & Matplotlib loss curves, ETA, and logs
> - **Architecture Explorer** (`/architecture`) — Interactive Transformer diagram & live causal attention heatmap
