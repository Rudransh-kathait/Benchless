#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -x ".venv/bin/python" ]; then
  echo "[ERROR] Virtual environment not found. Run ./scripts/setup.sh first."
  exit 1
fi

if [ ! -d "frontend/node_modules" ]; then
  echo "[ERROR] Frontend dependencies not found. Run ./scripts/setup.sh first."
  exit 1
fi

cleanup() {
  echo ""
  echo "Stopping Benchless servers..."
  kill "${BACKEND_PID:-}" "${FRONTEND_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting Benchless Backend on http://127.0.0.1:8000 ..."
.venv/bin/python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

echo "Starting Benchless Frontend on http://localhost:3000 ..."
(cd frontend && npm run dev) &
FRONTEND_PID=$!

echo "Frontend UI : http://localhost:3000"
echo "Backend API : http://127.0.0.1:8000/docs"
wait
