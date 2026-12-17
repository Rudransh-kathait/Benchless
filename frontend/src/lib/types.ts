export interface GPTConfigData {
  vocab_size: number;
  embed_dim: number;
  num_heads: number;
  num_layers: number;
  max_seq_len: number;
  dropout: number;
  learning_rate: number;
  ffn_multiplier?: number;
  bias?: boolean;
}

export interface ModelPreset {
  label: string;
  embed_dim: number;
  num_heads: number;
  num_layers: number;
  max_seq_len: number;
  vocab_size: number;
  dropout: number;
  learning_rate: number;
}

export interface ModelInfo {
  name: string;
  model_class: string;
  tokenizer_class: string;
  status: "trained" | "untrained";
  model_loaded: boolean;
  training_step: number;
  training_status: string;
  checkpoint_path: string | null;
  checkpoint_full_path: string | null;
  device: string;
  device_name: string;
  cuda_available: boolean;
  num_parameters: number;
  trainable_parameters: number;
  vocab_size: number;
  num_merges: number;
  config: GPTConfigData;
  presets: Record<string, ModelPreset>;
}

export interface CheckpointItem {
  filename: string;
  path: string;
  size_bytes: number;
  modified_at: string;
  step: number;
  dataset_name: string | null;
  embed_dim: number | null;
  num_layers: number | null;
  vocab_size: number | null;
  corrupted?: boolean;
}

export interface ChatSession {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count?: number;
}

export interface ChatMessage {
  id: number | string;
  session_id: string;
  role: "user" | "assistant";
  content: string;
  tokens_generated: number;
  duration_ms: number;
  model_step: number;
  created_at: string;
}

export interface DatasetItem {
  name: string;
  size_bytes: number;
  lines: number;
  chars: number;
  preview: string;
}

export interface TrainingStatus {
  status: "idle" | "running" | "paused" | "completed" | "stopped" | "error";
  error_message: string | null;
  run_id: string | null;
  dataset_name: string | null;
  current_step: number;
  total_steps: number;
  steps_completed: number;
  progress_percent: number;
  train_loss: number | null;
  val_loss: number | null;
  tokens_per_sec: number;
  elapsed_seconds: number;
  eta_seconds: number | null;
  device: string;
  logs: string[];
}

export interface TrainingMetric {
  step: number;
  train_loss: number;
  val_loss: number | null;
  lr: number;
  step_time_ms: number;
  created_at?: string;
}

export interface InspectResult {
  input_text: string;
  tokens: string[];
  token_ids: number[];
  shapes: {
    token_ids: number[];
    token_embedding: number[];
    positional_embedding: number[];
    attention_matrix: number[];
    ffn_hidden: number[];
    logits: number[];
  };
  layer_index: number;
  head_index: number;
  num_layers: number;
  num_heads: number;
  attention_weights: number[][];
  top_predictions: {
    token_id: number;
    token: string;
    probability: number;
  }[];
}
