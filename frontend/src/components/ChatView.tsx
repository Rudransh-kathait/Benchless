"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  AlertCircle,
  Bot,
  Check,
  Copy,
  Cpu,
  History,
  Loader2,
  Plus,
  Send,
  SlidersHorizontal,
  Sparkles,
  Square,
  Trash2,
  User,
} from "lucide-react";
import { api, streamChatRequest } from "@/lib/api";
import { ChatMessage, ChatSession, ModelInfo } from "@/lib/types";

const SAMPLE_PROMPTS = [
  "Hello! Who are you?",
  "What is a Transformer?",
  "Explain self-attention simply.",
  "What does causal masking mean?",
];

export function ChatView() {
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [sessions, setSessions] = useState<ChatSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [prompt, setPrompt] = useState("");
  const [streamingText, setStreamingText] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | number | null>(null);
  const [showSettings, setShowSettings] = useState(false);
  const [showHistoryMobile, setShowHistoryMobile] = useState(false);

  // Generation parameters
  const [mode, setMode] = useState<"chat" | "completion">("chat");
  const [maxNewTokens, setMaxNewTokens] = useState(100);
  const [temperature, setTemperature] = useState(0.7);
  const [topK, setTopK] = useState(40);
  const [topP, setTopP] = useState(0.9);
  const [repetitionPenalty, setRepetitionPenalty] = useState(1.15);

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  const loadInitialData = useCallback(async (sessionId?: string) => {
    try {
      const [info, hist] = await Promise.all([
        api.getModelInfo(),
        api.getChatHistory(sessionId),
      ]);
      setModelInfo(info);
      setSessions(hist.sessions);
      setActiveSessionId(hist.active_session_id);
      setMessages(hist.messages);
      setError(null);
    } catch (err) {
      setError((err as Error).message);
    }
  }, []);

  useEffect(() => {
    loadInitialData();
  }, [loadInitialData]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, streamingText]);

  const handleNewChat = async () => {
    try {
      const res = await api.createSession("New Chat");
      setActiveSessionId(res.session.id);
      setMessages([]);
      setSessions((prev) => [res.session, ...prev]);
      setError(null);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleSelectSession = async (id: string) => {
    setActiveSessionId(id);
    setShowHistoryMobile(false);
    try {
      const hist = await api.getChatHistory(id);
      setMessages(hist.messages);
      setError(null);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleClearConversation = async () => {
    if (!activeSessionId) {
      setMessages([]);
      return;
    }
    try {
      await api.clearChatHistory(activeSessionId);
      setMessages([]);
      const hist = await api.getChatHistory(activeSessionId);
      setSessions(hist.sessions);
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleDeleteSession = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await api.deleteSession(id);
      const remaining = sessions.filter((s) => s.id !== id);
      setSessions(remaining);
      if (activeSessionId === id) {
        if (remaining.length > 0) {
          handleSelectSession(remaining[0].id);
        } else {
          setActiveSessionId(null);
          setMessages([]);
        }
      }
    } catch (err) {
      setError((err as Error).message);
    }
  };

  const handleStop = async () => {
    try {
      await api.stopGeneration();
    } catch {
      // ignore
    }
    abortRef.current?.abort();
  };

  const handleCopy = async (id: string | number, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1600);
    } catch {
      // ignore
    }
  };

  const handleSend = async (customPrompt?: string) => {
    const text = (customPrompt ?? prompt).trim();
    if (!text) {
      setError("Please enter a prompt before sending.");
      return;
    }
    if (isGenerating) return;

    setError(null);
    if (!customPrompt) setPrompt("");

    const tempUserMsg: ChatMessage = {
      id: `temp-${Date.now()}`,
      session_id: activeSessionId || "",
      role: "user",
      content: text,
      tokens_generated: 0,
      duration_ms: 0,
      model_step: modelInfo?.training_step || 0,
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, tempUserMsg]);
    setStreamingText("");
    setIsGenerating(true);

    const controller = new AbortController();
    abortRef.current = controller;

    let resolvedSessionId = activeSessionId;

    await streamChatRequest(
      {
        prompt: text,
        session_id: activeSessionId,
        mode,
        max_new_tokens: maxNewTokens,
        temperature,
        top_k: topK,
        top_p: topP,
        repetition_penalty: repetitionPenalty,
      },
      {
        onStart: (data) => {
          resolvedSessionId = data.session_id;
          setActiveSessionId(data.session_id);
        },
        onToken: (tok) => {
          setStreamingText((prev) => prev + tok);
        },
        onDone: async (data) => {
          setIsGenerating(false);
          setStreamingText("");
          resolvedSessionId = data.session_id;
          setActiveSessionId(data.session_id);
          await loadInitialData(data.session_id);
        },
        onError: (msg) => {
          setIsGenerating(false);
          setStreamingText("");
          setError(msg);
          if (resolvedSessionId) {
            loadInitialData(resolvedSessionId);
          }
        },
      },
      controller.signal
    );

    setIsGenerating(false);
  };

  return (
    <div className="flex h-[calc(100vh-3.5rem)] lg:h-screen overflow-hidden">
      {/* Chat History Column */}
      <div
        className={`${
          showHistoryMobile
            ? "fixed inset-y-0 left-0 z-40 w-72 bg-white dark:bg-zinc-950 shadow-xl"
            : "hidden xl:flex"
        } xl:w-72 flex-col border-r border-slate-200 dark:border-zinc-800 bg-slate-50/70 dark:bg-zinc-950/60`}
      >
        <div className="p-3 border-b border-slate-200 dark:border-zinc-800 flex items-center justify-between gap-2">
          <button
            onClick={handleNewChat}
            className="flex-1 flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium transition-colors cursor-pointer"
          >
            <Plus className="w-4 h-4" />
            New Chat
          </button>
          {showHistoryMobile && (
            <button
              onClick={() => setShowHistoryMobile(false)}
              className="xl:hidden px-2 py-2 text-xs text-slate-500"
            >
              Close
            </button>
          )}
        </div>

        <div className="flex-1 overflow-y-auto p-2 space-y-1">
          {sessions.length === 0 ? (
            <div className="text-xs text-slate-400 dark:text-zinc-500 text-center py-8 px-3">
              No conversations yet. Start chatting with your GPT model!
            </div>
          ) : (
            sessions.map((s) => (
              <div
                key={s.id}
                onClick={() => handleSelectSession(s.id)}
                className={`group flex items-center justify-between gap-2 px-3 py-2.5 rounded-xl text-xs cursor-pointer transition-colors ${
                  activeSessionId === s.id
                    ? "bg-indigo-50 text-indigo-700 dark:bg-indigo-500/15 dark:text-indigo-300 font-medium"
                    : "text-slate-600 hover:bg-slate-200/70 dark:text-zinc-400 dark:hover:bg-zinc-900"
                }`}
              >
                <span className="truncate">{s.title}</span>
                <button
                  onClick={(e) => handleDeleteSession(s.id, e)}
                  className="opacity-0 group-hover:opacity-100 p-1 rounded hover:text-rose-500 transition-opacity"
                  title="Delete chat"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))
          )}
        </div>
      </div>

      {/* Main Chat Area */}
      <div className="flex-1 flex flex-col min-w-0 bg-white dark:bg-zinc-900/40">
        {/* Top Model Bar */}
        <div className="px-4 py-3 border-b border-slate-200 dark:border-zinc-800 flex flex-wrap items-center justify-between gap-3 bg-white/80 dark:bg-zinc-950/70 backdrop-blur">
          <div className="flex items-center gap-2.5 flex-wrap">
            <button
              onClick={() => setShowHistoryMobile(true)}
              className="xl:hidden p-2 rounded-lg border border-slate-200 dark:border-zinc-800 text-slate-600 dark:text-zinc-300"
              title="Chat history"
            >
              <History className="w-4 h-4" />
            </button>
            <h1 className="font-semibold text-sm sm:text-base">Benchless GPT Chat</h1>
            {modelInfo && (
              <div className="flex items-center gap-1.5 flex-wrap text-[11px]">
                <span className="px-2 py-0.5 rounded-full bg-slate-100 dark:bg-zinc-800 text-slate-700 dark:text-zinc-300 font-mono">
                  {modelInfo.model_class}
                </span>
                <span className="px-2 py-0.5 rounded-full bg-slate-100 dark:bg-zinc-800 text-slate-700 dark:text-zinc-300 font-mono">
                  {(modelInfo.num_parameters / 1000).toFixed(1)}K params
                </span>
                <span className="px-2 py-0.5 rounded-full bg-slate-100 dark:bg-zinc-800 text-slate-700 dark:text-zinc-300 font-mono">
                  {modelInfo.config.num_layers}L / {modelInfo.config.embed_dim}D
                </span>
                <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-slate-100 dark:bg-zinc-800 text-slate-700 dark:text-zinc-300 font-mono">
                  <Cpu className="w-3 h-3" />
                  {modelInfo.device.toUpperCase()}
                </span>
                <span
                  className={`px-2 py-0.5 rounded-full font-medium ${
                    modelInfo.status === "trained" && modelInfo.checkpoint_path
                      ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                      : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                  }`}
                >
                  {modelInfo.status === "trained" && modelInfo.checkpoint_path
                    ? `Trained · ${modelInfo.checkpoint_path} (Step ${modelInfo.training_step})`
                    : "Untrained · No Checkpoint"}
                </span>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setShowSettings((v) => !v)}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors cursor-pointer ${
                showSettings
                  ? "bg-indigo-50 border-indigo-300 text-indigo-700 dark:bg-indigo-500/15 dark:border-indigo-500/40 dark:text-indigo-300"
                  : "border-slate-200 dark:border-zinc-800 text-slate-600 dark:text-zinc-300 hover:bg-slate-100 dark:hover:bg-zinc-800"
              }`}
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              Sampling
            </button>
            <button
              onClick={handleClearConversation}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border border-slate-200 dark:border-zinc-800 text-slate-600 dark:text-zinc-300 hover:bg-slate-100 dark:hover:bg-zinc-800 transition-colors cursor-pointer"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear
            </button>
          </div>
        </div>

        {/* Sampling Settings Drawer */}
        {showSettings && (
          <div className="px-4 py-3 border-b border-slate-200 dark:border-zinc-800 bg-slate-50 dark:bg-zinc-950/90 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4 text-xs">
            <div>
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Mode
              </label>
              <select
                value={mode}
                onChange={(e) => setMode(e.target.value as "chat" | "completion")}
                className="w-full px-2.5 py-1.5 rounded-lg bg-white dark:bg-zinc-900 border border-slate-200 dark:border-zinc-800"
              >
                <option value="chat">Chat Turns</option>
                <option value="completion">Raw Completion</option>
              </select>
            </div>
            <div>
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Max Tokens: {maxNewTokens}
              </label>
              <input
                type="range"
                min={16}
                max={300}
                step={8}
                value={maxNewTokens}
                onChange={(e) => setMaxNewTokens(Number(e.target.value))}
                className="w-full accent-indigo-600"
              />
            </div>
            <div>
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Temperature: {temperature.toFixed(2)}
              </label>
              <input
                type="range"
                min={0}
                max={1.5}
                step={0.05}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-full accent-indigo-600"
              />
            </div>
            <div>
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Top-K: {topK}
              </label>
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="w-full accent-indigo-600"
              />
            </div>
            <div>
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Top-P: {topP.toFixed(2)}
              </label>
              <input
                type="range"
                min={0.1}
                max={1.0}
                step={0.05}
                value={topP}
                onChange={(e) => setTopP(Number(e.target.value))}
                className="w-full accent-indigo-600"
              />
            </div>
            <div>
              <label className="block text-slate-500 dark:text-zinc-400 mb-1 font-medium">
                Rep. Penalty: {repetitionPenalty.toFixed(2)}
              </label>
              <input
                type="range"
                min={1.0}
                max={1.8}
                step={0.05}
                value={repetitionPenalty}
                onChange={(e) => setRepetitionPenalty(Number(e.target.value))}
                className="w-full accent-indigo-600"
              />
            </div>
          </div>
        )}

        {/* Untrained Notice */}
        {modelInfo && (modelInfo.status !== "trained" || !modelInfo.checkpoint_path) && (
          <div className="mx-4 mt-3 px-4 py-3 rounded-xl bg-amber-50 dark:bg-amber-500/10 border border-amber-200 dark:border-amber-500/30 text-amber-800 dark:text-amber-200 text-xs flex flex-wrap items-center justify-between gap-2">
            <span>
              <strong>No trained model available. Please train the model before starting a conversation.</strong>{" "}
              (Current model status: untrained — no local checkpoint loaded from <code className="font-mono">checkpoints/</code>.)
            </span>
            <div className="flex items-center gap-2">
              <Link
                href="/dashboard"
                className="px-3 py-1.5 rounded-lg border border-amber-300 dark:border-amber-500/40 hover:bg-amber-100 dark:hover:bg-amber-500/20 font-medium transition-colors"
              >
                Load Checkpoint
              </Link>
              <Link
                href="/training"
                className="px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-500 text-white font-medium transition-colors"
              >
                Train Model →
              </Link>
            </div>
          </div>
        )}

        {/* Error Banner */}
        {error && (
          <div className="mx-4 mt-3 px-4 py-2.5 rounded-xl bg-rose-50 dark:bg-rose-500/10 border border-rose-200 dark:border-rose-500/30 text-rose-700 dark:text-rose-300 text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Messages Feed */}
        <div className="flex-1 overflow-y-auto px-4 py-6 space-y-5">
          {messages.length === 0 && !isGenerating ? (
            <div className="max-w-xl mx-auto text-center py-12 space-y-5">
              <div className="w-12 h-12 mx-auto rounded-2xl bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 flex items-center justify-center">
                <Sparkles className="w-6 h-6" />
              </div>
              <div>
                <h2 className="text-lg font-semibold">Talk to Your Local GPT Transformer</h2>
                <p className="text-sm text-slate-500 dark:text-zinc-400 mt-1">
                  Every token is predicted live by your PyTorch decoder-only Transformer using its trained weights and BPE vocabulary.
                </p>
              </div>
              <div className="grid sm:grid-cols-2 gap-2.5 text-left">
                {SAMPLE_PROMPTS.map((sp) => (
                  <button
                    key={sp}
                    disabled={!modelInfo || modelInfo.status !== "trained" || !modelInfo.checkpoint_path}
                    onClick={() => handleSend(sp)}
                    className="p-3 rounded-xl border border-slate-200 dark:border-zinc-800 hover:border-indigo-400 dark:hover:border-indigo-500/60 disabled:opacity-45 disabled:cursor-not-allowed bg-slate-50/70 dark:bg-zinc-900/60 text-xs font-medium text-slate-700 dark:text-zinc-200 transition-colors cursor-pointer"
                  >
                    {sp}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="max-w-3xl mx-auto space-y-5">
              {messages.map((msg) => {
                const isUser = msg.role === "user";
                return (
                  <div
                    key={msg.id}
                    className={`flex gap-3 ${isUser ? "justify-end" : "justify-start"}`}
                  >
                    {!isUser && (
                      <div className="w-8 h-8 rounded-xl bg-indigo-600 text-white flex items-center justify-center shrink-0 mt-0.5">
                        <Bot className="w-4 h-4" />
                      </div>
                    )}
                    <div
                      className={`max-w-[82%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                        isUser
                          ? "bg-indigo-600 text-white rounded-br-sm"
                          : "bg-slate-100 dark:bg-zinc-800/80 text-slate-900 dark:text-zinc-100 border border-slate-200/80 dark:border-zinc-700/60 rounded-bl-sm"
                      }`}
                    >
                      <div className="whitespace-pre-wrap break-words">
                        {msg.content || (
                          <span className="italic text-slate-400 dark:text-zinc-400">
                            (&lt;eos&gt; emitted immediately — 0 text tokens generated)
                          </span>
                        )}
                      </div>
                      {!isUser && (
                        <div className="mt-2 pt-2 border-t border-slate-200/70 dark:border-zinc-700/60 flex items-center justify-between gap-4 text-[11px] text-slate-500 dark:text-zinc-400">
                          <span className="font-mono">
                            {msg.tokens_generated} tokens · {msg.duration_ms.toFixed(0)} ms · step{" "}
                            {msg.model_step}
                          </span>
                          <button
                            onClick={() => handleCopy(msg.id, msg.content)}
                            className="inline-flex items-center gap-1 hover:text-slate-900 dark:hover:text-white transition-colors cursor-pointer"
                          >
                            {copiedId === msg.id ? (
                              <>
                                <Check className="w-3 h-3 text-emerald-500" />
                                Copied
                              </>
                            ) : (
                              <>
                                <Copy className="w-3 h-3" />
                                Copy
                              </>
                            )}
                          </button>
                        </div>
                      )}
                    </div>
                    {isUser && (
                      <div className="w-8 h-8 rounded-xl bg-slate-200 dark:bg-zinc-800 text-slate-700 dark:text-zinc-200 flex items-center justify-center shrink-0 mt-0.5">
                        <User className="w-4 h-4" />
                      </div>
                    )}
                  </div>
                );
              })}

              {/* Streaming assistant bubble */}
              {isGenerating && (
                <div className="flex gap-3 justify-start">
                  <div className="w-8 h-8 rounded-xl bg-indigo-600 text-white flex items-center justify-center shrink-0 mt-0.5">
                    <Loader2 className="w-4 h-4 animate-spin" />
                  </div>
                  <div className="max-w-[82%] rounded-2xl rounded-bl-sm px-4 py-3 text-sm leading-relaxed bg-slate-100 dark:bg-zinc-800/80 border border-indigo-300 dark:border-indigo-500/40">
                    <div className="whitespace-pre-wrap break-words">
                      {streamingText || (
                        <span className="text-slate-400 dark:text-zinc-400 italic">
                          Generating next tokens...
                        </span>
                      )}
                      <span className="inline-block w-1.5 h-4 ml-1 bg-indigo-500 animate-pulse align-middle" />
                    </div>
                  </div>
                </div>
              )}
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        {/* Prompt Input Bar */}
        <div className="p-4 border-t border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-950/70">
          <div className="max-w-3xl mx-auto flex items-end gap-2">
            <textarea
              rows={2}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSend();
                }
              }}
              placeholder={
                mode === "chat"
                  ? "Ask Benchless something... (Enter to send, Shift+Enter for newline)"
                  : "Enter raw text prefix to complete..."
              }
              className="flex-1 resize-none rounded-xl px-3.5 py-2.5 text-sm bg-slate-50 dark:bg-zinc-900 border border-slate-200 dark:border-zinc-800 focus:outline-none focus:ring-2 focus:ring-indigo-500"
            />
            {isGenerating ? (
              <button
                onClick={handleStop}
                className="px-4 py-2.5 rounded-xl bg-rose-600 hover:bg-rose-500 text-white text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer shrink-0 h-[44px]"
              >
                <Square className="w-4 h-4 fill-current" />
                Stop
              </button>
            ) : (
              <button
                onClick={() => handleSend()}
                disabled={
                  !prompt.trim() ||
                  !modelInfo ||
                  modelInfo.status !== "trained" ||
                  !modelInfo.checkpoint_path
                }
                className="px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-white text-sm font-medium inline-flex items-center gap-2 transition-colors cursor-pointer shrink-0 h-[44px]"
              >
                <Send className="w-4 h-4" />
                Send
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
