"use client";

import React, { useEffect, useState } from "react";
import { ArrowRight, Eye, Play, Sparkles } from "lucide-react";
import { api } from "@/lib/api";
import { InspectResult, ModelInfo } from "@/lib/types";

interface StageInfo {
  id: string;
  title: string;
  short: string;
  module: string;
  explanation: string;
  math: string;
  shapeFn: (info: ModelInfo | null) => string;
}

const STAGES: StageInfo[] = [
  {
    id: "input",
    title: "Input Text",
    short: "Raw prompt string",
    module: "Client Prompt",
    explanation:
      "The user supplies a raw UTF-8 prompt string. Autoregressive GPT models process the entire prompt in parallel and predict one token beyond the final position.",
    math: "s ∈ String",
    shapeFn: () => "Raw UTF-8 text",
  },
  {
    id: "tokenization",
    title: "Tokenization",
    short: "BPE subword IDs",
    module: "backend/model/tokenizer.py → BPETokenizer",
    explanation:
      "The Byte Pair Encoding (BPE) tokenizer splits text into frequent subword units and special markers (<|user|>, <|assistant|>, <eos>) and maps each unit to an integer ID.",
    math: "x = [t₁, t₂, ..., t_T],  t_i ∈ {0 .. V-1}",
    shapeFn: (info) => `[B, T]  (V = ${info?.vocab_size ?? 512})`,
  },
  {
    id: "tok_emb",
    title: "Token Embedding",
    short: "Discrete ID → Dense Vector",
    module: "backend/model/transformer.py → TokenEmbedding",
    explanation:
      "An embedding lookup table maps every integer token ID into a learnable continuous vector of width embed_dim so semantically similar tokens cluster in vector space.",
    math: "E_tok = W_e[x]  ∈ ℝ^(B × T × D)",
    shapeFn: (info) => `[B, T, ${info?.config.embed_dim ?? 128}]`,
  },
  {
    id: "pos_emb",
    title: "Positional Embedding",
    short: "Sequence order signal",
    module: "backend/model/transformer.py → PositionalEmbedding",
    explanation:
      "Because self-attention is permutation-equivariant, learned positional embeddings are added element-wise to encode token positions 0 through T-1.",
    math: "H₀ = Dropout(E_tok + E_pos[0:T])",
    shapeFn: (info) => `[B, T, ${info?.config.embed_dim ?? 128}]`,
  },
  {
    id: "mha",
    title: "Masked Multi-Head Attention",
    short: "Causal Q·Kᵀ / √d_k · V",
    module: "backend/model/attention.py → CausalMultiHeadSelfAttention",
    explanation:
      "Each token projects into Queries (Q), Keys (K), and Values (V) across H parallel heads. A lower-triangular causal mask sets future positions (j > i) to -∞ before Softmax so the model cannot peek ahead.",
    math: "Attn(Q,K,V) = Softmax((Q Kᵀ)/√d_h + M_causal) V",
    shapeFn: (info) =>
      `${info?.config.num_heads ?? 4} heads × [B, T, ${
        info ? info.config.embed_dim / info.config.num_heads : 32
      }]`,
  },
  {
    id: "ffn",
    title: "Feed Forward Network",
    short: "Expand 4× → GELU → Project",
    module: "backend/model/transformer.py → FeedForward",
    explanation:
      "Applies two position-wise linear transformations with a smooth GELU nonlinearity in between, giving each token non-linear feature transformation capacity after attention mixes context.",
    math: "FFN(x) = W₂ · GELU(W₁ x + b₁) + b₂",
    shapeFn: (info) =>
      `[B, T, ${info?.config.embed_dim ?? 128}] → [B, T, ${(info?.config.embed_dim ?? 128) * 4}] → [B, T, ${info?.config.embed_dim ?? 128}]`,
  },
  {
    id: "blocks",
    title: "Transformer Blocks",
    short: "N× Pre-LN + Residuals",
    module: "backend/model/transformer.py → TransformerBlock",
    explanation:
      "Stacks N identical decoder blocks. Each sub-layer uses Pre-LayerNorm and a residual skip connection (x + Sublayer(LN(x))) for stable gradient propagation.",
    math: "x' = x + Attn(LN₁(x));  y = x' + FFN(LN₂(x'))",
    shapeFn: (info) => `${info?.config.num_layers ?? 4} stacked blocks`,
  },
  {
    id: "linear",
    title: "Linear Layer",
    short: "LM Head (Weight-Tied)",
    module: "backend/model/transformer.py → GPTModel.lm_head",
    explanation:
      "After a final LayerNorm, the linear language modeling head projects hidden vectors from embed_dim to vocab_size unnormalized logits. Its weight matrix is tied to the Token Embedding matrix.",
    math: "logits = LN_f(H_N) · W_eᵀ  ∈ ℝ^(B × T × V)",
    shapeFn: (info) => `[B, T, ${info?.vocab_size ?? 512}]`,
  },
  {
    id: "softmax",
    title: "Next Token Prediction",
    short: "Softmax + Sampling",
    module: "backend/inference/generate.py → stream_generate",
    explanation:
      "During training, cross-entropy compares logits against shifted targets. During inference, temperature scaling, top-k, top-p, and Softmax convert the last token's logits into a next-token probability distribution.",
    math: "P(t_{T+1} | t_{1:T}) = Softmax(logits[-1] / τ)",
    shapeFn: (info) => `[1, ${info?.vocab_size ?? 512}] probabilities`,
  },
  {
    id: "output",
    title: "Generated Text",
    short: "Autoregressive decode loop",
    module: "backend/inference/generate.py",
    explanation:
      "The sampled token ID is appended to the context window and fed back into the Transformer until <eos>, a stop token, or max_new_tokens is reached, streaming decoded text live to the UI.",
    math: "t_{1:T} → t_{T+1} → decode(ids)",
    shapeFn: () => "Streamed UTF-8 tokens",
  },
];

export function ArchitectureView() {
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [selectedStageId, setSelectedStageId] = useState<string>("mha");

  // Live Inspector State
  const [probeText, setProbeText] = useState("What is self-attention?");
  const [layerIndex, setLayerIndex] = useState(0);
  const [headIndex, setHeadIndex] = useState(0);
  const [inspectResult, setInspectResult] = useState<InspectResult | null>(null);
  const [inspecting, setInspecting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getModelInfo()
      .then(setModelInfo)
      .catch((err) => setError((err as Error).message));
  }, []);

  const runInspection = async () => {
    if (!probeText.trim()) return;
    setInspecting(true);
    setError(null);
    try {
      const res = await api.inspectModel({
        text: probeText,
        layer_index: layerIndex,
        head_index: headIndex,
      });
      setInspectResult(res);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setInspecting(false);
    }
  };

  useEffect(() => {
    runInspection();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const activeStage = STAGES.find((s) => s.id === selectedStageId) || STAGES[0];

  return (
    <div className="max-w-6xl mx-auto p-4 sm:p-6 lg:p-8 space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">
          Transformer Architecture Explorer
        </h1>
        <p className="text-sm text-slate-500 dark:text-zinc-400">
          Click any stage in the decoder-only GPT pipeline to inspect its role, tensor shapes, and live forward-pass behavior.
        </p>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-rose-50 dark:bg-rose-500/10 border border-rose-200 dark:border-rose-500/30 text-rose-700 dark:text-rose-300 text-xs">
          {error}
        </div>
      )}

      {/* Interactive Flow Diagram */}
      <section className="rounded-2xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/50 p-5 space-y-4">
        <div className="flex flex-wrap items-center gap-2">
          {STAGES.map((stage, idx) => {
            const selected = stage.id === selectedStageId;
            return (
              <React.Fragment key={stage.id}>
                <button
                  onClick={() => setSelectedStageId(stage.id)}
                  className={`text-left px-3.5 py-2.5 rounded-xl border transition-all cursor-pointer ${
                    selected
                      ? "bg-indigo-600 text-white border-indigo-500 shadow-md shadow-indigo-500/20"
                      : "bg-slate-50 dark:bg-zinc-950 border-slate-200 dark:border-zinc-800 hover:border-indigo-400 dark:hover:border-indigo-500/60"
                  }`}
                >
                  <div className="text-[10px] font-mono opacity-75">
                    {String(idx + 1).padStart(2, "0")}
                  </div>
                  <div className="text-xs font-semibold">{stage.title}</div>
                  <div
                    className={`text-[10px] mt-0.5 ${
                      selected ? "text-indigo-100" : "text-slate-500 dark:text-zinc-400"
                    }`}
                  >
                    {stage.short}
                  </div>
                </button>
                {idx < STAGES.length - 1 && (
                  <ArrowRight className="w-3.5 h-3.5 text-slate-400 shrink-0 hidden sm:block" />
                )}
              </React.Fragment>
            );
          })}
        </div>

        {/* Selected Stage Details */}
        <div className="rounded-xl bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800 p-4 grid md:grid-cols-3 gap-4">
          <div className="md:col-span-2 space-y-2">
            <div className="flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-indigo-500" />
              <h2 className="font-semibold text-base">{activeStage.title}</h2>
            </div>
            <p className="text-sm text-slate-600 dark:text-zinc-300 leading-relaxed">
              {activeStage.explanation}
            </p>
            <div className="text-xs font-mono text-indigo-600 dark:text-indigo-400 pt-1">
              {activeStage.module}
            </div>
          </div>
          <div className="space-y-2.5 text-xs">
            <div className="p-3 rounded-xl bg-white dark:bg-zinc-900 border border-slate-200 dark:border-zinc-800">
              <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                Equation / Operation
              </div>
              <div className="font-mono mt-1 text-slate-800 dark:text-zinc-200 break-words">
                {activeStage.math}
              </div>
            </div>
            <div className="p-3 rounded-xl bg-white dark:bg-zinc-900 border border-slate-200 dark:border-zinc-800">
              <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                Live Tensor Shape
              </div>
              <div className="font-mono mt-1 text-emerald-600 dark:text-emerald-400">
                {activeStage.shapeFn(modelInfo)}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Live Forward Pass Inspector */}
      <section className="rounded-2xl border border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-900/50 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <Eye className="w-4 h-4 text-emerald-500" />
            <h2 className="font-semibold text-base">Live Forward-Pass Inspector</h2>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <label className="flex items-center gap-1.5">
              <span className="text-slate-500 dark:text-zinc-400">Layer:</span>
              <select
                value={layerIndex}
                onChange={(e) => setLayerIndex(Number(e.target.value))}
                className="px-2 py-1 rounded-lg bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800 font-mono"
              >
                {Array.from({ length: modelInfo?.config.num_layers ?? 4 }, (_, i) => (
                  <option key={i} value={i}>
                    L{i}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-1.5">
              <span className="text-slate-500 dark:text-zinc-400">Head:</span>
              <select
                value={headIndex}
                onChange={(e) => setHeadIndex(Number(e.target.value))}
                className="px-2 py-1 rounded-lg bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800 font-mono"
              >
                {Array.from({ length: modelInfo?.config.num_heads ?? 4 }, (_, i) => (
                  <option key={i} value={i}>
                    H{i}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>

        <div className="flex gap-2">
          <input
            type="text"
            value={probeText}
            onChange={(e) => setProbeText(e.target.value)}
            placeholder="Enter a short phrase to inspect tokenization, causal attention, and next-token probabilities..."
            className="flex-1 px-3.5 py-2 rounded-xl text-sm bg-slate-50 dark:bg-zinc-950 border border-slate-200 dark:border-zinc-800"
          />
          <button
            onClick={runInspection}
            disabled={inspecting || !probeText.trim()}
            className="px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-xs font-semibold inline-flex items-center gap-1.5 cursor-pointer"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            {inspecting ? "Inspecting..." : "Run Live Forward Pass"}
          </button>
        </div>

        {inspectResult && (
          <div className="grid lg:grid-cols-2 gap-6 pt-2">
            {/* Tokens & Next-Token Predictions */}
            <div className="space-y-4">
              <div>
                <div className="text-xs font-semibold text-slate-500 dark:text-zinc-400 mb-2">
                  BPE Tokens & IDs ({inspectResult.tokens.length} tokens)
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {inspectResult.tokens.map((tok, i) => (
                    <span
                      key={i}
                      className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-xs font-mono bg-slate-100 dark:bg-zinc-800 border border-slate-200 dark:border-zinc-700"
                    >
                      <span>{tok.replace(/ /g, "·")}</span>
                      <span className="text-[10px] text-indigo-500">
                        #{inspectResult.token_ids[i]}
                      </span>
                    </span>
                  ))}
                </div>
              </div>

              <div>
                <div className="text-xs font-semibold text-slate-500 dark:text-zinc-400 mb-2">
                  Top-6 Next Token Softmax Probabilities
                </div>
                <div className="space-y-2">
                  {inspectResult.top_predictions.map((pred) => (
                    <div key={pred.token_id} className="space-y-1">
                      <div className="flex justify-between text-xs font-mono">
                        <span>
                          &ldquo;{pred.token.replace(/\n/g, "\\n")}&rdquo; (#{pred.token_id})
                        </span>
                        <span>{(pred.probability * 100).toFixed(1)}%</span>
                      </div>
                      <div className="h-2 rounded-full bg-slate-200 dark:bg-zinc-800 overflow-hidden">
                        <div
                          className="h-full bg-indigo-500 rounded-full"
                          style={{ width: `${Math.min(100, pred.probability * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>

            {/* Causal Attention Heatmap */}
            <div>
              <div className="text-xs font-semibold text-slate-500 dark:text-zinc-400 mb-2">
                Causal Self-Attention Matrix (Layer {inspectResult.layer_index}, Head{" "}
                {inspectResult.head_index})
              </div>
              <div className="overflow-x-auto rounded-xl border border-slate-200 dark:border-zinc-800 p-3 bg-slate-50 dark:bg-zinc-950">
                <table className="border-collapse text-[10px] font-mono">
                  <thead>
                    <tr>
                      <th className="p-1 text-left text-slate-400">q \ k</th>
                      {inspectResult.tokens.map((t, j) => (
                        <th key={j} className="p-1 text-center text-slate-500 max-w-[44px] truncate">
                          {t.replace(/ /g, "·")}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {inspectResult.attention_weights.map((row, i) => (
                      <tr key={i}>
                        <td className="p-1 pr-2 text-slate-500 max-w-[56px] truncate">
                          {inspectResult.tokens[i]?.replace(/ /g, "·")}
                        </td>
                        {row.map((val, j) => (
                          <td
                            key={j}
                            title={`Query "${inspectResult.tokens[i]}" → Key "${inspectResult.tokens[j]}": ${val}`}
                            className="p-1.5 text-center rounded-xs border border-white/10"
                            style={{
                              backgroundColor:
                                j > i
                                  ? "rgba(100, 116, 139, 0.08)"
                                  : `rgba(99, 102, 241, ${Math.min(0.95, 0.1 + val * 0.9)})`,
                              color: j > i ? "#94a3b8" : val > 0.45 ? "#ffffff" : "inherit",
                            }}
                          >
                            {j > i ? "—" : val.toFixed(2)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="text-[11px] text-slate-500 dark:text-zinc-400 mt-2">
                Upper-triangular cells (&ldquo;—&rdquo;) are masked to -∞ before Softmax so future tokens cannot influence past tokens.
              </p>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
