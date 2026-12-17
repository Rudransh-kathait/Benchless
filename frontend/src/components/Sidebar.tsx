"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  BrainCircuit,
  Cpu,
  Flame,
  LayoutDashboard,
  Menu,
  MessageSquare,
  Moon,
  Network,
  Sun,
  X,
} from "lucide-react";
import { api } from "@/lib/api";
import { useTheme } from "./ThemeProvider";

const NAV_ITEMS = [
  { href: "/", label: "Chat & Generate", icon: MessageSquare },
  { href: "/dashboard", label: "Model Dashboard", icon: LayoutDashboard },
  { href: "/training", label: "Training Studio", icon: Flame },
  { href: "/architecture", label: "Architecture", icon: Network },
];

export function Sidebar() {
  const pathname = usePathname();
  const { theme, toggleTheme } = useTheme();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [statusBadge, setStatusBadge] = useState<{
    connected: boolean;
    device: string;
    training: string;
  }>({ connected: false, device: "checking...", training: "idle" });

  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const h = await api.health();
        if (active) {
          setStatusBadge({
            connected: true,
            device: h.cuda_available ? "GPU (CUDA)" : "CPU",
            training: h.training_status,
          });
        }
      } catch {
        if (active) {
          setStatusBadge({ connected: false, device: "offline", training: "offline" });
        }
      }
    };
    poll();
    const timer = setInterval(poll, 5000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, []);

  const navContent = (
    <div className="flex flex-col h-full justify-between p-4">
      <div>
        {/* Brand */}
        <div className="flex items-center justify-between mb-6 px-1">
          <Link
            href="/"
            onClick={() => setMobileOpen(false)}
            className="flex items-center gap-2.5 group"
          >
            <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center text-white shadow-md shadow-indigo-500/20">
              <BrainCircuit className="w-5 h-5" />
            </div>
            <div>
              <div className="font-semibold text-base tracking-tight text-slate-900 dark:text-white">
                Benchless
              </div>
              <div className="text-[11px] text-slate-500 dark:text-zinc-400">
                GPT Decoder Transformer
              </div>
            </div>
          </Link>
          <button
            onClick={() => setMobileOpen(false)}
            className="lg:hidden p-1.5 rounded-lg text-slate-500 hover:bg-slate-200 dark:hover:bg-zinc-800"
            aria-label="Close navigation"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Navigation Links */}
        <nav className="space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive =
              item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className={`flex items-center gap-3 px-3 py-2.5 rounded-xl text-sm font-medium transition-all ${
                  isActive
                    ? "bg-indigo-50 text-indigo-700 dark:bg-indigo-500/15 dark:text-indigo-300 shadow-xs"
                    : "text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-zinc-400 dark:hover:bg-zinc-800/70 dark:hover:text-zinc-100"
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>
      </div>

      {/* Footer status & theme toggle */}
      <div className="space-y-3 pt-4 border-t border-slate-200 dark:border-zinc-800">
        <div className="rounded-xl bg-slate-100 dark:bg-zinc-900 p-3 text-xs space-y-1.5 border border-slate-200/80 dark:border-zinc-800">
          <div className="flex items-center justify-between">
            <span className="text-slate-500 dark:text-zinc-400 font-medium">Backend API</span>
            <span className="flex items-center gap-1.5 font-medium">
              <span
                className={`w-2 h-2 rounded-full ${
                  statusBadge.connected
                    ? "bg-emerald-500 animate-pulse"
                    : "bg-rose-500"
                }`}
              />
              {statusBadge.connected ? "Connected" : "Offline"}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-slate-500 dark:text-zinc-400">Compute</span>
            <span className="inline-flex items-center gap-1 font-mono text-[11px] text-slate-700 dark:text-zinc-200">
              <Cpu className="w-3 h-3" />
              {statusBadge.device}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-slate-500 dark:text-zinc-400">Trainer</span>
            <span className="capitalize font-medium text-indigo-600 dark:text-indigo-400">
              {statusBadge.training}
            </span>
          </div>
        </div>

        <button
          onClick={toggleTheme}
          className="w-full flex items-center justify-between px-3 py-2 rounded-xl text-xs font-medium bg-slate-100 hover:bg-slate-200 dark:bg-zinc-900 dark:hover:bg-zinc-800 text-slate-700 dark:text-zinc-200 border border-slate-200 dark:border-zinc-800 transition-colors cursor-pointer"
        >
          <span>{theme === "dark" ? "Dark Mode" : "Light Mode"}</span>
          {theme === "dark" ? (
            <Moon className="w-4 h-4 text-indigo-400" />
          ) : (
            <Sun className="w-4 h-4 text-amber-500" />
          )}
        </button>
      </div>
    </div>
  );

  return (
    <>
      {/* Mobile top bar */}
      <header className="lg:hidden sticky top-0 z-30 flex items-center justify-between px-4 py-3 bg-white/90 dark:bg-zinc-950/90 backdrop-blur border-b border-slate-200 dark:border-zinc-800">
        <div className="flex items-center gap-2">
          <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center text-white">
            <BrainCircuit className="w-4 h-4" />
          </div>
          <span className="font-semibold text-sm">Benchless</span>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={toggleTheme}
            className="p-2 rounded-lg text-slate-600 dark:text-zinc-300 hover:bg-slate-100 dark:hover:bg-zinc-800"
            aria-label="Toggle theme"
          >
            {theme === "dark" ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
          </button>
          <button
            onClick={() => setMobileOpen(true)}
            className="p-2 rounded-lg text-slate-600 dark:text-zinc-300 hover:bg-slate-100 dark:hover:bg-zinc-800"
            aria-label="Open menu"
          >
            <Menu className="w-5 h-5" />
          </button>
        </div>
      </header>

      {/* Mobile slide-over */}
      {mobileOpen && (
        <div className="lg:hidden fixed inset-0 z-40 flex">
          <div
            className="fixed inset-0 bg-black/50 backdrop-blur-xs"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-50 w-68 max-w-[80vw] bg-white dark:bg-zinc-950 border-r border-slate-200 dark:border-zinc-800 h-full">
            {navContent}
          </aside>
        </div>
      )}

      {/* Desktop persistent sidebar */}
      <aside className="hidden lg:block w-64 shrink-0 border-r border-slate-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 h-screen sticky top-0">
        {navContent}
      </aside>
    </>
  );
}
