"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  BarChart3,
  FileText,
  Pause,
  Play,
  RotateCcw,
  Square,
  Terminal,
  Upload,
} from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { API_BASE, api } from "@/lib/api";
import { DatasetItem, TrainingMetric, TrainingStatus } from "@/lib/types";

function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return "—";
  const s = Math.max(0, Math.round(seconds));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return m > 0 ? `${m}m ${rem}s` : `${rem}s`;
}

export function TrainingView() {
  const [datasets, setDatasets] = useState<DatasetItem[]>([]);
  const [selectedDataset, setSelectedDataset] = useState("sample.txt");
  const [totalSteps, setTotalSteps] = useState(250);
  const [batchSize, setBatchSize] = useState(8);
  const [learningRate, setLearningRate] = useState(0.003);
  const [evalInterval, setEvalInterval] = useState(25);
  const [seqLen, setSeqLen] = useState(128);
  const [resumeFromCkpt, setResumeFromCkpt] = useState(false);

  const [status, setStatus] = useState<TrainingStatus | null>(null);
  const [metrics, setMetrics] = useState<TrainingMetric[]>([]);
  const [showMatplotlib, setShowMatplotlib] = useState(false);
  const [plotVersion, setPlotVersion] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [infoMsg, setInfoMsg] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const logsEndRef = useRef<HTMLDivElement | null>(null);

  const loadInitial = useCallback(async () => {
    try {
      const [dsRes, metricsRes] = await Promise.all([
        api.getDatasets(),
        api.getTrainingMetrics(),
      ]);
      setDatasets(dsRes.datasets);
      if (dsRes.datasets.length > 0 && !dsRes.datasets.some((d) => d.name === selectedDataset)) {
        setSelectedDataset(dsRes.datasets[0].name);
      }
      setStatus(metricsRes.status);
      setMetrics(metricsRes.metrics);
      setError(null);
    } catch (err) {
      setError((err as Error).message);
    }
  }, [selectedDataset]);

  useEffect(() => {
    loadInitial();
  }, [loadInitial]);

  // Subscribe to SSE training stream for real-time updates
  useEffect(() => {
    const es = new EventSource(`${API_BASE}/api/training/stream`);

    es.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.type === "snapshot") {
          setStatus(data.status);
          if (Array.isArray(data.metrics)) setMetrics(data.metrics);
        } else if (data.type === "metric") {
          setStatus(data.status);
          if (data.metric) {
            setMetrics((prev) => {
              const filtered = prev.filter((m) => m.step !== data.metric.step);
              return [...filtered, data.metric].slice(-500);
            });
          }
        } else if (data.type === "log") {
          setStatus((prev) =>
            prev ? { ...prev, logs: [...prev.logs, data.log].slice(-250) } : prev
          );
        } else if (data.type === "status" || data.type === "heartbeat") {
          if (data.status) setStatus(data.status);
          if (data.data) setStatus(data.data);
        } else if (data.type === "done") {
          if (data.status) setStatus(data.status);
          setPlotVersion((v) => v + 1);
        } else if (data.type === "error") {
          if (data.status) setStatus(data.status);
          setError(data.error || "Training error occurred.");
        }
      } catch {
        // ignore malformed SSE packet
      }
    };

    return () => {
      es.close();
    };
  }, []);

  useEffect(() => {
    logsEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [status?.logs?.length]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError(null);
    setInfoMsg(null);
    try {
      const res = await api.uploadDataset(file);
      const dsRes = await api.getDatasets();
      setDatasets(dsRes.datasets);
      setSelectedDataset(res.dataset.name);
      setInfoMsg(res.message);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleStart = async () => {
    setError(null);
    setInfoMsg(null);
    setMetrics([]);
    try {
      const st = await api.startTraining({
        dataset_name: selectedDataset,
        total_steps: totalSteps,
        batch_size: batchSize,
        learning_rate: learningRate,
        eval_interval: evalInterval,
        save_interval: Math.max(25, evalInterval * 2),
        seq_len: seqLen,
        resume_from_checkpoint: resumeFromCkpt,
      });
      setStatus(st);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handlePause = async () => {
    setError(null);
    try {
      const st = await api.pauseTraining();
      setStatus(st);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleResume = async () => {
    setError(null);
    try {
      const st = await api.resumeTraining({
        additional_steps: totalSteps,
        dataset_name: selectedDataset,
      });
      setStatus(st);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleStop = async () => {
    setError(null);
    try {
      const st = await api.stopTraining();
      setStatus(st);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const isRunning = status?.status === "running";
  const isPaused = status?.status === "paused";
  const activeDatasetObj = datasets.find((d) => d.name === selectedDataset);

  return (
    <div className="max-w-6xl mx-auto p-4 sm:p-6 lg:p-8 space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Training Studio</h1>
          <p className="text-sm text-slate-500 dark:text-zinc-400">
            Select or upload a text corpus, train your GPT Transformer with AdamW, and monitor live loss curves.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <input
            ref={fileInputRef}
            type="file"
            accept=".txt,text/plain"
            onChange={handleUpload}
            className="hidden"
          />
          <button
            onClick={() => fileInputRef.current?.click()}
            disabled={uploading || isRunning}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-medium border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 hover:bg-slate-100 dark:hover:bg-zinc-800 disabled:opacity-50 transition-colors cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            {uploading ? "Uploading..." : "Upload .txt Dataset"}
          </button>
        </div>
      </div>

      {(error || status?.error_message) && (
        <div className="p-3.5 rounded-xl bg-rose-50 dark:bg-rose-500/10 border border-rose-200 dark:border-rose-500/30 text-rose-700 dark:text-rose-300 text-sm flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error || status?.error_message}</span>
        </div>
      )}

      {infoMsg && (
        <div className="p-3.5 rounded-xl bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30 text-emerald-700 dark:text-emerald-300 text-sm">
          {infoMsg}
        </div>
      )}

      {/* Top Controls + Dataset Preview */}
      <div className="grid lg:grid-cols-3 gap-6">
        <section className="lg:col-span-2 rounded-2xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/50 p-5 space-y-4">
          <div className="grid sm:grid-cols-3 gap-3.5 text-xs">
            <div className="sm:col-span-1">
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Dataset (.txt)
              </label>
              <select
                value={selectedDataset}
                onChange={(e) => setSelectedDataset(e.target.value)}
                disabled={isRunning || isPaused}
                className="w-full px-3 py-2 rounded-xl bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800"
              >
                {datasets.map((d) => (
                  <option key={d.name} value={d.name}>
                    {d.name} ({(d.size_bytes / 1024).toFixed(1)} KB)
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Training Steps
              </label>
              <input
                type="number"
                min={10}
                max={20000}
                step={25}
                value={totalSteps}
                disabled={isRunning || isPaused}
                onChange={(e) => setTotalSteps(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-xl bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800 font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Batch Size
              </label>
              <input
                type="number"
                min={1}
                max={64}
                value={batchSize}
                disabled={isRunning || isPaused}
                onChange={(e) => setBatchSize(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-xl bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800 font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Learning Rate
              </label>
              <input
                type="number"
                min={0.0001}
                max={0.05}
                step={0.0005}
                value={learningRate}
                disabled={isRunning || isPaused}
                onChange={(e) => setLearningRate(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-xl bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800 font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Eval Interval
              </label>
              <input
                type="number"
                min={5}
                max={500}
                step={5}
                value={evalInterval}
                disabled={isRunning || isPaused}
                onChange={(e) => setEvalInterval(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-xl bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800 font-mono"
              />
            </div>
            <div>
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Sequence Length
              </label>
              <input
                type="number"
                min={16}
                max={512}
                step={16}
                value={seqLen}
                disabled={isRunning || isPaused}
                onChange={(e) => setSeqLen(Number(e.target.value))}
                className="w-full px-3 py-2 rounded-xl bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800 font-mono"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
            <label className="inline-flex items-center gap-2 text-xs text-slate-600 dark:text-zinc-300 cursor-pointer">
              <input
                type="checkbox"
                checked={resumeFromCkpt}
                disabled={isRunning || isPaused}
                onChange={(e) => setResumeFromCkpt(e.target.checked)}
                className="rounded accent-indigo-600"
              />
              Resume from <code className="font-mono">latest.pt</code> checkpoint
            </label>

            <div className="flex flex-wrap items-center gap-2">
              {!isRunning && !isPaused && (
                <button
                  onClick={handleStart}
                  className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-semibold inline-flex items-center gap-1.5 transition-colors cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5 fill-current" />
                  Start Training
                </button>
              )}
              {isRunning && (
                <button
                  onClick={handlePause}
                  className="px-4 py-2 rounded-xl bg-amber-500 hover:bg-amber-400 text-white text-xs font-semibold inline-flex items-center gap-1.5 transition-colors cursor-pointer"
                >
                  <Pause className="w-3.5 h-3.5 fill-current" />
                  Pause
                </button>
              )}
              {isPaused && (
                <button
                  onClick={handleResume}
                  className="px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold inline-flex items-center gap-1.5 transition-colors cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Resume
                </button>
              )}
              {(isRunning || isPaused) && (
                <button
                  onClick={handleStop}
                  className="px-4 py-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-white text-xs font-semibold inline-flex items-center gap-1.5 transition-colors cursor-pointer"
                >
                  <Square className="w-3.5 h-3.5 fill-current" />
                  Stop
                </button>
              )}
            </div>
          </div>

          {/* Progress Bar & Stats */}
          <div className="pt-2 space-y-2 border-t border-slate-200 dark:border-zinc-800">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium capitalize">
                Status:{" "}
                <span className="text-indigo-600 dark:text-indigo-400 font-semibold">
                  {status?.status || "idle"}
                </span>
              </span>
              <span className="font-mono text-slate-500 dark:text-zinc-400">
                {status?.steps_completed ?? 0} / {status?.total_steps ?? totalSteps} steps (
                {status?.progress_percent ?? 0}%) · Global Step {status?.current_step ?? 0}
              </span>
            </div>
            <div className="w-full h-2.5 rounded-full bg-slate-200 dark:bg-zinc-800 overflow-hidden">
              <div
                className="h-full bg-gradient-to-r from-indigo-500 to-emerald-500 transition-all duration-300"
                style={{ width: `${status?.progress_percent ?? 0}%` }}
              />
            </div>
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 pt-1 text-xs">
              <MiniStat label="Train Loss" value={status?.train_loss?.toFixed(4) ?? "—"} />
              <MiniStat label="Val Loss" value={status?.val_loss?.toFixed(4) ?? "—"} />
              <MiniStat label="Throughput" value={`${status?.tokens_per_sec ?? 0} tok/s`} />
              <MiniStat label="Elapsed" value={formatDuration(status?.elapsed_seconds)} />
              <MiniStat label="Est. Remaining" value={formatDuration(status?.eta_seconds)} />
            </div>
          </div>
        </section>

        {/* Dataset Preview */}
        <section className="rounded-2xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/50 p-5 flex flex-col">
          <div className="flex items-center gap-2 mb-3">
            <FileText className="w-4 h-4 text-indigo-500" />
            <h2 className="font-semibold text-base">Corpus Preview</h2>
          </div>
          {activeDatasetObj ? (
            <>
              <div className="text-[11px] text-slate-500 dark:text-zinc-400 mb-2 font-mono">
                {activeDatasetObj.lines.toLocaleString()} lines ·{" "}
                {activeDatasetObj.chars.toLocaleString()} chars
              </div>
              <pre className="flex-1 text-[11px] font-mono bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800 rounded-xl p-3 overflow-auto max-h-56 whitespace-pre-wrap text-slate-700 dark:text-zinc-300">
                {activeDatasetObj.preview}
              </pre>
            </>
          ) : (
            <div className="text-xs text-slate-400 py-8 text-center">No dataset selected.</div>
          )}
        </section>
      </div>

      {/* Charts + Logs */}
      <div className="grid lg:grid-cols-3 gap-6">
        <section className="lg:col-span-2 rounded-2xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/50 p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BarChart3 className="w-4 h-4 text-emerald-500" />
              <h2 className="font-semibold text-base">Training & Validation Loss</h2>
            </div>
            <button
              onClick={() => {
                setShowMatplotlib((v) => !v);
                setPlotVersion((v) => v + 1);
              }}
              className="px-3 py-1 rounded-lg text-xs font-medium border border-slate-200 dark:border-zinc-800 hover:bg-slate-100 dark:hover:bg-zinc-800 cursor-pointer"
            >
              {showMatplotlib ? "Show Interactive Chart" : "Show Matplotlib PNG"}
            </button>
          </div>

          {showMatplotlib ? (
            <div className="rounded-xl overflow-hidden border border-slate-200 dark:border-zinc-800 bg-white flex items-center justify-center min-h-[280px]">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={`${API_BASE}/api/training/plot?v=${plotVersion}`}
                alt="Matplotlib Training Loss Curve"
                className="max-h-[320px] w-auto object-contain"
              />
            </div>
          ) : metrics.length === 0 ? (
            <div className="h-72 flex items-center justify-center text-xs text-slate-400 dark:text-zinc-500 border border-dashed border-slate-200 dark:border-zinc-800 rounded-xl">
              Start training to stream live cross-entropy loss metrics.
            </div>
          ) : (
            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={metrics}>
                  <CartesianGrid strokeDasharray="3 3" strokeOpacity={0.2} />
                  <XAxis dataKey="step" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#18181b",
                      borderColor: "#3f3f46",
                      borderRadius: "10px",
                      fontSize: "12px",
                      color: "#f4f4f5",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Line
                    type="monotone"
                    dataKey="train_loss"
                    name="Train Loss"
                    stroke="#6366f1"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="val_loss"
                    name="Validation Loss"
                    stroke="#10b981"
                    strokeWidth={2}
                    connectNulls
                    dot={{ r: 3 }}
                    isAnimationActive={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </section>

        {/* Logs Console */}
        <section className="rounded-2xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/50 p-5 flex flex-col">
          <div className="flex items-center gap-2 mb-3">
            <Terminal className="w-4 h-4 text-amber-500" />
            <h2 className="font-semibold text-base">Training Logs</h2>
          </div>
          <div className="flex-1 rounded-xl bg-zinc-950 text-zinc-200 font-mono text-[11px] p-3 overflow-y-auto max-h-72 min-h-[16rem] space-y-1">
            {status?.logs && status.logs.length > 0 ? (
              status.logs.map((line, i) => (
                <div key={i} className="leading-relaxed break-words">
                  {line}
                </div>
              ))
            ) : (
              <div className="text-zinc-500">Waiting for training run...</div>
            )}
            <div ref={logsEndRef} />
          </div>
        </section>
      </div>
    </div>
  );
}

function MiniStat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl bg-slate-50 dark:bg-zinc-950 border border-slate-200/80 dark:border-zinc-800 px-3 py-2">
      <div className="text-[10px] text-slate-500 dark:text-zinc-400">{label}</div>
      <div className="font-mono font-semibold text-xs mt-0.5">{value}</div>
    </div>
  );
}
