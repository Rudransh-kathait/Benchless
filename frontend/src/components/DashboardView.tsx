"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  Download,
  HardDrive,
  Layers,
  RefreshCw,
  Save,
  Sliders,
} from "lucide-react";
import { api } from "@/lib/api";
import { CheckpointItem, ModelInfo } from "@/lib/types";

export function DashboardView() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [checkpoints, setCheckpoints] = useState<CheckpointItem[]>([]);
  const [ckptName, setCkptName] = useState("benchless_saved.pt");
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Editable model config
  const [embedDim, setEmbedDim] = useState(128);
  const [numHeads, setNumHeads] = useState(4);
  const [numLayers, setNumLayers] = useState(4);
  const [maxSeqLen, setMaxSeqLen] = useState(128);
  const [vocabSize, setVocabSize] = useState(512);
  const [dropout, setDropout] = useState(0.1);
  const [learningRate, setLearningRate] = useState(0.003);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [modelRes, ckptRes] = await Promise.all([
        api.getModelInfo(),
        api.getCheckpoints(),
      ]);
      setInfo(modelRes);
      setCheckpoints(ckptRes.checkpoints);
      setEmbedDim(modelRes.config.embed_dim);
      setNumHeads(modelRes.config.num_heads);
      setNumLayers(modelRes.config.num_layers);
      setMaxSeqLen(modelRes.config.max_seq_len);
      setVocabSize(modelRes.config.vocab_size);
      setDropout(modelRes.config.dropout);
      setLearningRate(modelRes.config.learning_rate);
      setError(null);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const applyPreset = (key: string) => {
    if (!info?.presets?.[key]) return;
    const p = info.presets[key];
    setEmbedDim(p.embed_dim);
    setNumHeads(p.num_heads);
    setNumLayers(p.num_layers);
    setMaxSeqLen(p.max_seq_len);
    setVocabSize(p.vocab_size);
    setDropout(p.dropout);
    setLearningRate(p.learning_rate);
  };

  const handleApplyConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusyAction("config");
    setMessage(null);
    setError(null);
    try {
      const updated = await api.updateModelConfig({
        embed_dim: embedDim,
        num_heads: numHeads,
        num_layers: numLayers,
        max_seq_len: maxSeqLen,
        vocab_size: vocabSize,
        dropout,
        learning_rate: learningRate,
        dataset_name: "sample.txt",
      });
      setInfo(updated);
      setMessage(
        `Initialized fresh GPTModel with ${updated.num_parameters.toLocaleString()} parameters.`
      );
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusyAction(null);
    }
  };

  const handleSaveCheckpoint = async () => {
    setBusyAction("save");
    setMessage(null);
    setError(null);
    try {
      const res = await api.saveCheckpoint(ckptName);
      setMessage(res.message);
      const ckptRes = await api.getCheckpoints();
      setCheckpoints(ckptRes.checkpoints);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusyAction(null);
    }
  };

  const handleLoadCheckpoint = async (filename: string) => {
    setBusyAction(`load-${filename}`);
    setMessage(null);
    setError(null);
    try {
      const res = await api.loadCheckpoint(filename);
      setInfo(res.model);
      setEmbedDim(res.model.config.embed_dim);
      setNumHeads(res.model.config.num_heads);
      setNumLayers(res.model.config.num_layers);
      setMaxSeqLen(res.model.config.max_seq_len);
      setVocabSize(res.model.config.vocab_size);
      setDropout(res.model.config.dropout);
      setLearningRate(res.model.config.learning_rate);
      setMessage(res.message);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusyAction(null);
    }
  };

  return (
    <div className="max-w-6xl mx-auto p-4 sm:p-6 lg:p-8 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Model Dashboard</h1>
          <p className="text-sm text-slate-500 dark:text-zinc-400">
            Inspect active Transformer dimensions, tune model hyperparameters, and manage checkpoints.
          </p>
        </div>
        <button
          onClick={loadData}
          disabled={loading}
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-medium border border-slate-200 dark:border-zinc-800 hover:bg-slate-100 dark:hover:bg-zinc-900 transition-colors cursor-pointer"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {error && (
        <div className="p-3.5 rounded-xl bg-rose-50 dark:bg-rose-500/10 border border-rose-200 dark:border-rose-500/30 text-rose-700 dark:text-rose-300 text-sm flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {message && (
        <div className="p-3.5 rounded-xl bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30 text-emerald-700 dark:text-emerald-300 text-sm flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>{message}</span>
        </div>
      )}

      {/* Telemetry Stat Cards */}
      {info && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <StatCard
            label="Model Status"
            value={info.status === "trained" ? `Trained (Step ${info.training_step})` : "Untrained"}
            sub={`Loader: ${info.model_loaded ? "Active in Memory" : "Unloaded"}`}
          />
          <StatCard
            label="Parameters"
            value={info.num_parameters.toLocaleString()}
            sub={`Vocab: ${info.vocab_size} tokens (${info.num_merges} merges)`}
          />
          <StatCard
            label="Transformer Shape"
            value={`${info.config.num_layers} Layers · ${info.config.embed_dim} Dim`}
            sub={`${info.config.num_heads} Heads · Context ${info.config.max_seq_len}`}
          />
          <StatCard
            label="Compute & Trainer"
            value={info.cuda_available ? `GPU (${info.device_name})` : "CPU Mode"}
            sub={`Training status: ${info.training_status}`}
          />
        </div>
      )}

      <div className="grid lg:grid-cols-2 gap-6">
        {/* Hyperparameter Configurator */}
        <section className="rounded-2xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/50 p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Sliders className="w-4 h-4 text-indigo-500" />
              <h2 className="font-semibold text-base">Architecture Hyperparameters</h2>
            </div>
            {info?.presets && (
              <div className="flex items-center gap-1.5 flex-wrap">
                {Object.entries(info.presets).map(([key, preset]) => (
                  <button
                    key={key}
                    type="button"
                    onClick={() => applyPreset(key)}
                    className="px-2.5 py-1 rounded-lg text-[11px] font-medium bg-slate-100 hover:bg-indigo-50 hover:text-indigo-700 dark:bg-zinc-800 dark:hover:bg-indigo-500/20 dark:hover:text-indigo-300 transition-colors cursor-pointer"
                  >
                    {preset.label.split(" ")[0]}
                  </button>
                ))}
              </div>
            )}
          </div>

          <form onSubmit={handleApplyConfig} className="grid grid-cols-2 gap-3.5 text-xs">
            <FieldInput label="Embedding Dim" value={embedDim} onChange={setEmbedDim} min={16} max={1024} step={16} />
            <FieldInput label="Attention Heads" value={numHeads} onChange={setNumHeads} min={1} max={32} step={1} />
            <FieldInput label="Transformer Layers" value={numLayers} onChange={setNumLayers} min={1} max={24} step={1} />
            <FieldInput label="Max Sequence Length" value={maxSeqLen} onChange={setMaxSeqLen} min={16} max={1024} step={16} />
            <FieldInput label="Target Vocab Size" value={vocabSize} onChange={setVocabSize} min={128} max={16000} step={64} />
            <FieldInput label="Dropout" value={dropout} onChange={setDropout} min={0} max={0.5} step={0.05} isFloat />
            <div className="col-span-2">
              <FieldInput label="Default Learning Rate" value={learningRate} onChange={setLearningRate} min={0.0001} max={0.05} step={0.0005} isFloat />
            </div>

            <div className="col-span-2 pt-2 flex items-center justify-between gap-3">
              <span className="text-[11px] text-slate-500 dark:text-zinc-400">
                Note: Embedding Dim must be divisible by Attention Heads.
              </span>
              <button
                type="submit"
                disabled={busyAction === "config"}
                className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white font-medium inline-flex items-center gap-2 transition-colors cursor-pointer"
              >
                <Layers className="w-3.5 h-3.5" />
                {busyAction === "config" ? "Initializing..." : "Initialize Model"}
              </button>
            </div>
          </form>
        </section>

        {/* Checkpoint Manager */}
        <section className="rounded-2xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/50 p-5 space-y-4 flex flex-col">
          <div className="flex items-center gap-2">
            <HardDrive className="w-4 h-4 text-emerald-500" />
            <h2 className="font-semibold text-base">Checkpoint Manager</h2>
          </div>

          <div className="flex gap-2">
            <input
              type="text"
              value={ckptName}
              onChange={(e) => setCkptName(e.target.value)}
              placeholder="checkpoint_name.pt"
              className="flex-1 px-3 py-2 rounded-xl text-xs bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800 font-mono"
            />
            <button
              onClick={handleSaveCheckpoint}
              disabled={busyAction === "save"}
              className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-xs font-medium inline-flex items-center gap-1.5 transition-colors cursor-pointer"
            >
              <Save className="w-3.5 h-3.5" />
              {busyAction === "save" ? "Saving..." : "Save Checkpoint"}
            </button>
          </div>

          <div className="flex-1 overflow-y-auto max-h-72 space-y-2 pr-1">
            {checkpoints.length === 0 ? (
              <div className="text-xs text-slate-400 dark:text-zinc-500 py-8 text-center border border-dashed border-slate-200 dark:border-zinc-800 rounded-xl">
                No checkpoints saved yet. Save the current model or train in Training Studio.
              </div>
            ) : (
              checkpoints.map((c) => (
                <div
                  key={c.filename}
                  className="p-3 rounded-xl border border-slate-200 dark:border-zinc-800 bg-slate-50/70 dark:bg-zinc-950/70 flex items-center justify-between gap-3"
                >
                  <div className="min-w-0">
                    <div className="text-xs font-mono font-semibold truncate">{c.filename}</div>
                    <div className="text-[11px] text-slate-500 dark:text-zinc-400">
                      Step {c.step} · {(c.size_bytes / 1024).toFixed(1)} KB
                      {c.embed_dim ? ` · ${c.num_layers}L/${c.embed_dim}D` : ""}
                      {c.dataset_name ? ` · ${c.dataset_name}` : ""}
                    </div>
                  </div>
                  <button
                    onClick={() => handleLoadCheckpoint(c.filename)}
                    disabled={busyAction === `load-${c.filename}` || Boolean(c.corrupted)}
                    className="px-3 py-1.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white text-xs font-medium inline-flex items-center gap-1.5 shrink-0 cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" />
                    {busyAction === `load-${c.filename}` ? "Loading..." : "Load"}
                  </button>
                </div>
              ))
            )}
          </div>
        </section>
      </div>
    </div>
  );
}

function StatCard({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <div className="rounded-2xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/50 p-4 space-y-1">
      <div className="text-xs text-slate-500 dark:text-zinc-400 font-medium">{label}</div>
      <div className="text-base sm:text-lg font-bold tracking-tight truncate">{value}</div>
      <div className="text-[11px] text-slate-500 dark:text-zinc-400 truncate flex items-center gap-1">
        <Cpu className="w-3 h-3 shrink-0 opacity-60" />
        <span>{sub}</span>
      </div>
    </div>
  );
}

function FieldInput({
  label,
  value,
  onChange,
  min,
  max,
  step,
  isFloat = false,
}: {
  label: string;
  value: number;
  onChange: (val: number) => void;
  min: number;
  max: number;
  step: number;
  isFloat?: boolean;
}) {
  return (
    <div>
      <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
        {label}
      </label>
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) =>
          onChange(isFloat ? parseFloat(e.target.value) || 0 : parseInt(e.target.value, 10) || 0)
        }
        className="w-full px-3 py-2 rounded-xl bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800 font-mono"
      />
    </div>
  );
}
