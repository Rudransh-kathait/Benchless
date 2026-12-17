#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=================================================="
echo "  Benchless GPT - Linux/macOS Setup"
echo "=================================================="

PYTHON_BIN="python3"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  PYTHON_BIN="python"
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "[ERROR] Python 3.11+ not found. Please install Python first."
  exit 1
fi

if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "[ERROR] Node.js and npm are required. Please install Node.js 20+."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "[1/3] Creating virtual environment in .venv ..."
  "$PYTHON_BIN" -m venv .venv
else
  echo "[1/3] Virtual environment .venv already exists."
fi

echo "[2/3] Installing Python dependencies..."
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r backend/requirements.txt

echo "[3/3] Installing Next.js frontend dependencies..."
(cd frontend && npm install)

echo ""
echo "Setup complete! Run ./scripts/start.sh to launch Benchless."
