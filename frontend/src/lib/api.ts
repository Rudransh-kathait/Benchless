import {
  ChatMessage,
  ChatSession,
  CheckpointItem,
  DatasetItem,
  InspectResult,
  ModelInfo,
  TrainingMetric,
  TrainingStatus,
} from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: {
        ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
        ...(init?.headers || {}),
      },
    });
  } catch {
    throw new Error(
      `Cannot connect to Benchless backend at ${API_BASE}. Make sure FastAPI is running on port 8000.`
    );
  }

  if (!res.ok) {
    let detail = `Request failed with status ${res.status}`;
    try {
      const data = await res.json();
      if (data?.detail) {
        detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
      }
    } catch {
      // Ignore non-JSON error bodies.
    }
    throw new Error(detail);
  }

  return res.json() as Promise<T>;
}

export const api = {
  health: () =>
    apiFetch<{
      status: string;
      torch_version: string;
      device: string;
      device_name: string;
      cuda_available: boolean;
      model_loaded: boolean;
      training_status: string;
    }>("/api/health"),

  getModelInfo: () => apiFetch<ModelInfo>("/api/model/info"),

  updateModelConfig: (payload: {
    vocab_size: number;
    embed_dim: number;
    num_heads: number;
    num_layers: number;
    max_seq_len: number;
    dropout: number;
    learning_rate: number;
    dataset_name?: string;
  }) =>
    apiFetch<ModelInfo>("/api/model/config", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getCheckpoints: () =>
    apiFetch<{ checkpoints: CheckpointItem[] }>("/api/model/checkpoints"),

  saveCheckpoint: (filename: string) =>
    apiFetch<{ message: string; filename: string; step: number }>("/api/model/save", {
      method: "POST",
      body: JSON.stringify({ filename }),
    }),

  loadCheckpoint: (filename: string) =>
    apiFetch<{ message: string; model: ModelInfo }>("/api/model/load", {
      method: "POST",
      body: JSON.stringify({ filename }),
    }),

  inspectModel: (payload: { text: string; layer_index?: number; head_index?: number }) =>
    apiFetch<InspectResult>("/api/model/inspect", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getChatHistory: (sessionId?: string) =>
    apiFetch<{
      sessions: ChatSession[];
      active_session_id: string | null;
      messages: ChatMessage[];
    }>(`/api/chat/history${sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : ""}`),

  createSession: (title = "New Chat") =>
    apiFetch<{ session: ChatSession }>("/api/chat/sessions", {
      method: "POST",
      body: JSON.stringify({ title }),
    }),

  clearChatHistory: (sessionId?: string) =>
    apiFetch<{ message: string }>(
      `/api/chat/history${sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : ""}`,
      { method: "DELETE" }
    ),

  deleteSession: (sessionId: string) =>
    apiFetch<{ message: string }>(`/api/chat/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE",
    }),

  stopGeneration: () =>
    apiFetch<{ status: string }>("/api/chat/stop", { method: "POST" }),

  getDatasets: () => apiFetch<{ datasets: DatasetItem[] }>("/api/datasets"),

  uploadDataset: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return apiFetch<{ message: string; dataset: DatasetItem }>("/api/datasets/upload", {
      method: "POST",
      body: form,
    });
  },

  startTraining: (payload: {
    dataset_name: string;
    total_steps: number;
    batch_size: number;
    learning_rate: number;
    eval_interval: number;
    save_interval: number;
    seq_len?: number;
    resume_from_checkpoint: boolean;
  }) =>
    apiFetch<TrainingStatus>("/api/training/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  pauseTraining: () =>
    apiFetch<TrainingStatus>("/api/training/pause", { method: "POST" }),

  resumeTraining: (payload?: { additional_steps?: number; dataset_name?: string }) =>
    apiFetch<TrainingStatus>("/api/training/resume", {
      method: "POST",
      body: JSON.stringify(payload || {}),
    }),

  stopTraining: () =>
    apiFetch<TrainingStatus>("/api/training/stop", { method: "POST" }),

  getTrainingStatus: () => apiFetch<TrainingStatus>("/api/training/status"),

  getTrainingMetrics: () =>
    apiFetch<{ metrics: TrainingMetric[]; status: TrainingStatus }>("/api/training/metrics"),

  getPlotUrl: () => `${API_BASE}/api/training/plot?t=${Date.now()}`,
};

export async function streamChatRequest(
  payload: {
    prompt: string;
    session_id?: string | null;
    mode: "chat" | "completion";
    max_new_tokens: number;
    temperature: number;
    top_k: number;
    top_p: number;
    repetition_penalty: number;
  },
  handlers: {
    onStart?: (data: { session_id: string; model_step: number }) => void;
    onToken: (token: string) => void;
    onDone: (data: {
      session_id: string;
      text: string;
      message: ChatMessage;
      tokens_generated: number;
      duration_ms: number;
      stopped: boolean;
      model_step: number;
    }) => void;
    onError: (message: string) => void;
  },
  signal?: AbortSignal
): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/api/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal,
    });
  } catch (err) {
    if ((err as Error).name === "AbortError") return;
    handlers.onError(
      `Cannot connect to Benchless backend at ${API_BASE}. Make sure FastAPI is running on port 8000.`
    );
    return;
  }

  if (!res.ok || !res.body) {
    let detail = `Streaming failed (${res.status})`;
    try {
      const errJson = await res.json();
      if (errJson?.detail) detail = errJson.detail;
    } catch {
      // ignore
    }
    handlers.onError(detail);
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("data:")) continue;
        const jsonStr = trimmed.slice(5).trim();
        if (!jsonStr) continue;
        try {
          const evt = JSON.parse(jsonStr);
          if (evt.type === "start") handlers.onStart?.(evt);
          else if (evt.type === "token") handlers.onToken(evt.token || "");
          else if (evt.type === "done") handlers.onDone(evt);
          else if (evt.type === "error") handlers.onError(evt.error || "Generation error");
        } catch {
          // ignore malformed SSE chunk
        }
      }
    }
  } catch (err) {
    if ((err as Error).name !== "AbortError") {
      handlers.onError((err as Error).message || "Stream interrupted");
    }
  }
}
