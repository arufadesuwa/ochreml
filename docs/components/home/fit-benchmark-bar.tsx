'use client';

import { useState } from 'react';
import Link from 'next/link';
import { ArrowRight } from 'lucide-react';

interface FitBenchmarkItem {
  id: string;
  label: string;
  call: string;
  baselineName: string;
  baselineMs: number;
  ochreMs: number;
  speedup: string;
  shape: string;
}

const BENCHMARKS: FitBenchmarkItem[] = [
  {
    id: 'optics',
    label: 'OPTICS',
    call: 'OPTICS().fit(X)',
    baselineName: 'scikit-learn',
    baselineMs: 378.55,
    ochreMs: 3.67,
    speedup: '103.0x',
    shape: '(350, 8)',
  },
  {
    id: 'gamma',
    label: 'GammaRegressor',
    call: 'GammaRegressor().fit(X, y)',
    baselineName: 'scikit-learn',
    baselineMs: 70.71,
    ochreMs: 0.79,
    speedup: '89.0x',
    shape: '(1200, 12)',
  },
  {
    id: 'iforest',
    label: 'IsolationForest',
    call: 'IsolationForest().fit(X)',
    baselineName: 'scikit-learn',
    baselineMs: 102.4,
    ochreMs: 1.83,
    speedup: '55.9x',
    shape: '(1500, 12)',
  },
  {
    id: 'mlp',
    label: 'MLP (nn)',
    call: 'Sequential.fit(X, y)',
    baselineName: 'PyTorch',
    baselineMs: 6755.95,
    ochreMs: 7.34,
    speedup: '920.9x',
    shape: '(1024, 32)',
  },
];

const MONKEY_ARMS_ASCII = String.raw`  \       /
   \ .-. /
   @(o.o)@
    ( - )
    |   |    .-.
    |   |\  /  /
   / \ / \'-'-'
  ^   ^`;

const MONKEY_TAIL_ASCII = String.raw`      |
      )
     (
      \  / \
       \/   \
        |   |
       /|   |\
       @(o^o)@
        '---'`;

const MONKEY_ONE_ARM_ASCII = String.raw`    \
     \ .-.
     @(o_o)@
      ( ~ )\
      |   | \
    .-|   |
   /  / \ /
  '--^   ^`;

function formatMs(ms: number): string {
  return ms >= 1000
    ? `${ms.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })} ms`
    : `${ms.toFixed(2)} ms`;
}

function formatTick(ms: number): string {
  if (ms === 0) return '0';
  if (ms >= 1000) return `${(ms / 1000).toFixed(1)}s`;
  return `${Math.round(ms)}ms`;
}

export function FitBenchmarkBar() {
  const [selectedId, setSelectedId] = useState<string>(BENCHMARKS[0].id);
  const current = BENCHMARKS.find((b) => b.id === selectedId) ?? BENCHMARKS[0];
  const ochrePct = Math.max(0.8, (current.ochreMs / current.baselineMs) * 100);
  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => current.baselineMs * f);

  return (
    <section className="relative z-10 mx-auto max-w-6xl px-4 py-12 sm:px-6 sm:py-16">
      {/* Header + Estimator Selector */}
      <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.18em] text-amber-600 dark:text-amber-400">
            Measured .fit() Latency · CPU 4-Core (v0.3.7)
          </p>
          <h2 className="mt-1.5 text-2xl font-bold tracking-tight text-fd-foreground sm:text-3xl">
            Life is too short to wait for{' '}
            <code className="text-amber-600 dark:text-amber-400">.fit()</code>
          </h2>
        </div>

        <div
          role="tablist"
          aria-label="Select benchmark estimator"
          className="flex flex-wrap gap-1.5 font-mono text-[11px]"
        >
          {BENCHMARKS.map((item) => {
            const active = item.id === current.id;
            return (
              <button
                key={item.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => setSelectedId(item.id)}
                className={`cursor-pointer rounded-md border px-2.5 py-1.5 transition-colors ${
                  active
                    ? 'border-amber-500/60 bg-amber-500/15 font-semibold text-amber-700 dark:text-amber-300'
                    : 'border-fd-border bg-fd-card/70 text-fd-muted-foreground hover:text-fd-foreground'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* Unified Horizontal Bar Plot directly on the open canvas */}
      <div className="mt-8">
        {/* Plot title bar */}
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-fd-muted-foreground">
          <span>
            <span className="font-semibold text-fd-foreground">{current.call}</span> · shape{' '}
            {current.shape}
          </span>
          <span>lower is faster</span>
        </div>

        {/* Plot Grid: Left Y-Axis Labels | Right Shared Plot Area */}
        <div className="grid grid-cols-1 gap-y-2 sm:grid-cols-[7.5rem_1fr] sm:gap-x-3">
          {/* Y-Axis Labels Column (desktop) */}
          <div className="hidden flex-col justify-between py-4 text-right font-mono text-xs sm:flex">
            <div className="flex h-7 items-center justify-end font-semibold text-fd-muted-foreground">
              {current.baselineName}
            </div>
            <div className="flex h-7 items-center justify-end font-bold text-amber-600 dark:text-amber-400">
              ochreml
            </div>
          </div>

          {/* Plot Canvas with shared Y-axis, X-axis, and dashed vertical gridlines */}
          <div className="relative">
            <div className="relative border-b-2 border-l-2 border-fd-foreground/25 py-4 pr-2">
              {/* Continuous Vertical Dashed Gridlines across the ENTIRE plot */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 flex justify-between"
              >
                <span className="h-full border-l border-transparent" />
                <span className="h-full border-l border-dashed border-fd-border/70" />
                <span className="h-full border-l border-dashed border-fd-border/70" />
                <span className="h-full border-l border-dashed border-fd-border/70" />
                <span className="h-full border-l border-dashed border-fd-border/70" />
              </div>

              {/* Series 1: Baseline (100% width bar + monkeys hanging inside the plot canvas) */}
              <div className="relative z-10">
                <div className="mb-1 flex items-center justify-between pl-2 font-mono text-[11px] sm:hidden">
                  <span className="font-semibold text-fd-muted-foreground">
                    {current.baselineName}
                  </span>
                  <span className="font-semibold text-rose-600 dark:text-rose-400">
                    {formatMs(current.baselineMs)}
                  </span>
                </div>

                {/* Bar stretching straight out from Y-axis to 100% */}
                <div className="relative flex h-7 w-full items-center justify-end rounded-r-md bg-gradient-to-r from-neutral-400/80 via-neutral-500/85 to-rose-500/85 pr-2.5 shadow-xs dark:from-neutral-700 dark:via-neutral-600 dark:to-rose-500/75">
                  <span className="hidden font-mono text-[11px] font-semibold text-white drop-shadow-xs sm:inline">
                    {formatMs(current.baselineMs)}
                  </span>
                </div>

                {/* Monkeys swinging directly off the bottom edge of the baseline bar inside the plot */}
                <div
                  role="img"
                  aria-label="Playful ASCII monkeys named atar, akmal, and adit swinging from the bottom of the long baseline bar inside the benchmark plot"
                  className="relative h-32 w-full overflow-hidden select-none sm:h-36"
                >
                  <div className="absolute top-0 left-[4%] flex flex-col items-center sm:left-[14%]">
                    <pre className="ochre-monkey-swing -mt-[2px] w-fit font-mono text-[8.5px] leading-[1.1] font-semibold text-fd-foreground/85 sm:text-[10px]">
                      {MONKEY_ARMS_ASCII}
                    </pre>
                    <span className="mt-0.5 font-mono text-[10px] font-semibold text-fd-muted-foreground">
                      atar
                    </span>
                  </div>

                  <div className="absolute top-0 left-[37%] flex flex-col items-center sm:left-[44%]">
                    <pre className="ochre-monkey-swing -mt-[2px] w-fit font-mono text-[8.5px] leading-[1.1] font-semibold text-rose-600/90 [animation-delay:-0.9s] dark:text-rose-400/90 sm:text-[10px]">
                      {MONKEY_ONE_ARM_ASCII}
                    </pre>
                    <span className="mt-0.5 font-mono text-[10px] font-semibold text-rose-600/90 dark:text-rose-400/90">
                      akmal
                    </span>
                  </div>

                  <div className="absolute top-0 left-[66%] flex items-start gap-2 sm:left-[70%]">
                    <div className="flex flex-col items-center">
                      <pre className="ochre-monkey-swing -mt-[2px] w-fit font-mono text-[8.5px] leading-[1.1] font-semibold text-amber-700 [animation-delay:-1.7s] dark:text-amber-400 sm:text-[10px]">
                        {MONKEY_TAIL_ASCII}
                      </pre>
                      <span className="mt-0.5 font-mono text-[10px] font-semibold text-amber-600/90 dark:text-amber-400/90">
                        adit
                      </span>
                    </div>
                    <span className="mt-5 hidden rounded border border-fd-border bg-fd-card/90 px-2 py-0.5 font-mono text-[10px] text-fd-muted-foreground md:inline-block">
                      still fitting...
                    </span>
                  </div>
                </div>
              </div>

              {/* Series 2: OchreML (same 0ms Y-axis origin, razor-short glowing bar + inline callout) */}
              <div className="relative z-10">
                <div className="mb-1 flex items-center justify-between pl-2 font-mono text-[11px] sm:hidden">
                  <span className="font-bold text-amber-600 dark:text-amber-400">ochreml</span>
                  <span className="font-semibold text-fd-foreground">
                    {formatMs(current.ochreMs)} ({current.speedup})
                  </span>
                </div>

                <div className="flex h-7 items-center gap-2.5">
                  <div
                    style={{ width: `${ochrePct}%` }}
                    className="h-full min-w-[8px] rounded-r-md bg-gradient-to-r from-amber-600 to-amber-400 shadow-[0_0_14px_rgba(245,158,11,0.55)] transition-[width] duration-500 ease-out"
                  />
                  <div className="flex items-center gap-2 font-mono text-xs">
                    <span className="font-semibold text-fd-foreground">
                      {formatMs(current.ochreMs)}
                    </span>
                    <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[11px] font-bold text-amber-700 dark:text-amber-400">
                      {current.speedup} faster
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* X-Axis Tick Marks & Scale Labels */}
            <div className="mt-2 flex justify-between font-mono text-[10px] text-fd-muted-foreground">
              {ticks.map((t, idx) => (
                <span key={idx} className={idx === 0 ? '' : 'text-right'}>
                  {formatTick(t)}
                </span>
              ))}
            </div>
            <p className="mt-1 text-center font-mono text-[10px] uppercase tracking-[0.14em] text-fd-muted-foreground/80">
              fit() duration
            </p>
          </div>
        </div>
      </div>

      {/* Footer metadata + Benchmarks link */}
      <div className="mt-6 flex flex-wrap items-center justify-between gap-3 font-mono text-[11px] text-fd-muted-foreground">
        <span>Exact numerical parity · 62/62 CPU wins · 0 external deps</span>
        <Link
          href="/docs/core/explanation/benchmarks"
          className="inline-flex items-center gap-1 font-medium text-amber-600 hover:underline dark:text-amber-400"
        >
          Full Benchmark Suite
          <ArrowRight className="size-3.5" />
        </Link>
      </div>
    </section>
  );
}
