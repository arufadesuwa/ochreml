import { CheckCircle2, Cpu, Database, Lock, Server, ShieldCheck } from 'lucide-react';

const CORE_CHIPS = [
  { name: 'OPTICS', badge: '103.0x' },
  { name: 'GammaRegressor', badge: '82.0x' },
  { name: 'IsolationForest', badge: '40.4x' },
  { name: 'HistGradientBoosting', badge: '62/62' },
  { name: 'GaussianProcess', badge: 'f64' },
  { name: 'Ridge', badge: '0.61ms' },
  { name: 'PCA', badge: 'Rayon' },
  { name: 'KMeans', badge: 'SIMD' },
];

export function CoreBentoVisual() {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute inset-x-0 top-0 h-56 overflow-hidden [mask-image:linear-gradient(to_top,transparent_8%,#000_55%)]"
    >
      {/* Top marquee of estimator chips */}
      <div className="mt-4 flex w-max gap-2 ochre-marquee-track">
        {[...CORE_CHIPS, ...CORE_CHIPS].map((chip, idx) => (
          <div
            key={`${chip.name}-${idx}`}
            className="flex items-center gap-1.5 rounded-md border border-fd-border bg-fd-background/85 px-2.5 py-1 font-mono text-[10.5px] shadow-xs"
          >
            <span className="text-fd-foreground">{chip.name}</span>
            <span className="rounded bg-amber-500/15 px-1 py-0.5 text-[9.5px] font-semibold text-amber-700 dark:text-amber-400">
              {chip.badge}
            </span>
          </div>
        ))}
      </div>

      {/* Main 1-line diff + cold import comparison */}
      <div className="mt-3.5 grid grid-cols-1 gap-2.5 px-5 sm:grid-cols-12">
        <div className="sm:col-span-8 rounded-lg border border-fd-border bg-fd-background/90 p-3 font-mono text-[11px] leading-relaxed shadow-xs transition-transform duration-300 group-hover:-translate-y-0.5">
          <div className="mb-1.5 flex items-center justify-between text-[10px] text-fd-muted-foreground">
            <span>train.py</span>
            <span className="text-emerald-600 dark:text-emerald-400">1-line drop-in</span>
          </div>
          <div className="rounded bg-rose-500/10 px-1.5 py-0.5 text-rose-700 dark:text-rose-400">
            - from sklearn.linear_model import Ridge
          </div>
          <div className="mt-0.5 rounded bg-emerald-500/10 px-1.5 py-0.5 text-emerald-700 dark:text-emerald-400">
            + from ochreml.linear_model import Ridge
          </div>
          <div className="mt-1 px-1.5 text-fd-muted-foreground">
            model = Ridge(alpha=1.0, device=&quot;auto&quot;).fit(X, y)
          </div>
        </div>

        <div className="hidden sm:flex sm:col-span-4 flex-col justify-between rounded-lg border border-fd-border bg-fd-background/90 p-3 font-mono text-[10.5px] shadow-xs transition-transform duration-300 group-hover:-translate-y-0.5">
          <div className="text-[10px] uppercase tracking-wider text-fd-muted-foreground">
            Cold Import
          </div>
          <div className="space-y-1.5">
            <div>
              <div className="flex justify-between text-fd-foreground">
                <span>ochreml</span>
                <span className="font-semibold text-amber-600 dark:text-amber-400">0.61 ms</span>
              </div>
              <div className="mt-0.5 h-1.5 w-full rounded-full bg-fd-muted">
                <div className="h-full w-[4%] rounded-full bg-amber-500" />
              </div>
            </div>
            <div>
              <div className="flex justify-between text-fd-muted-foreground">
                <span>sklearn</span>
                <span>987.5 ms</span>
              </div>
              <div className="mt-0.5 h-1.5 w-full rounded-full bg-fd-muted">
                <div className="h-full w-full rounded-full bg-fd-muted-foreground/40" />
              </div>
            </div>
          </div>
          <div className="text-[10px] font-semibold text-emerald-600 dark:text-emerald-400">
            1,618x faster startup
          </div>
        </div>
      </div>
    </div>
  );
}

const NN_BARS = [
  { label: 'MLP (CPU 4c)', speedup: '898.8x', width: 'w-full' },
  { label: 'Conv2d (CUDA)', speedup: '80.2x', width: 'w-[72%]' },
  { label: 'RNN (CUDA)', speedup: '42.0x', width: 'w-[52%]' },
];

export function NnBentoVisual() {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute inset-x-0 top-0 h-56 overflow-hidden px-5 pt-5 [mask-image:linear-gradient(to_top,transparent_8%,#000_55%)]"
    >
      {/* Architecture graph pills */}
      <div className="rounded-lg border border-fd-border bg-fd-background/90 p-3 font-mono text-[10px] shadow-xs transition-transform duration-300 group-hover:-translate-y-0.5">
        <div className="flex items-center justify-between text-fd-muted-foreground">
          <span className="rounded border border-fd-border bg-fd-card px-1.5 py-0.5 text-fd-foreground">
            Tensor f32/bf16
          </span>
          <span>-&gt;</span>
          <span className="rounded border border-fd-border bg-fd-card px-1.5 py-0.5 text-fd-foreground">
            RoPE + GQA
          </span>
          <span>-&gt;</span>
          <span className="rounded border border-amber-500/40 bg-amber-500/10 px-1.5 py-0.5 font-semibold text-amber-700 dark:text-amber-400">
            LoRA
          </span>
        </div>

        {/* Speedup bars vs PyTorch */}
        <div className="mt-3 space-y-2 border-t border-fd-border pt-2.5">
          {NN_BARS.map((bar) => (
            <div key={bar.label}>
              <div className="flex items-center justify-between text-[10px]">
                <span className="text-fd-muted-foreground">{bar.label}</span>
                <span className="font-semibold text-amber-600 dark:text-amber-400">
                  {bar.speedup}
                </span>
              </div>
              <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded-full bg-fd-muted">
                <div
                  className={`h-full rounded-full bg-gradient-to-r from-amber-600 to-amber-400 ${bar.width}`}
                />
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

const CLI_ROWS = [
  { rank: '1', model: 'HistGB', r2: '0.941', time: '0.04s', bar: 'w-[94%]', best: true },
  { rank: '2', model: 'RandomForest', r2: '0.928', time: '0.09s', bar: 'w-[92%]', best: false },
  { rank: '3', model: 'Ridge', r2: '0.894', time: '0.01s', bar: 'w-[89%]', best: false },
];

export function CliBentoVisual() {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute inset-x-0 top-0 h-56 overflow-hidden px-5 pt-5 [mask-image:linear-gradient(to_top,transparent_8%,#000_55%)]"
    >
      <div className="rounded-lg border border-fd-border bg-fd-background/90 p-3 font-mono text-[10px] shadow-xs transition-transform duration-300 group-hover:-translate-y-0.5">
        <div className="flex items-center gap-1.5 border-b border-fd-border pb-2 text-fd-muted-foreground">
          <span className="size-2 rounded-full bg-rose-500/70" />
          <span className="size-2 rounded-full bg-amber-500/70" />
          <span className="size-2 rounded-full bg-emerald-500/70" />
          <span className="ml-1 truncate text-fd-foreground">
            $ ochreml compare housing.csv -t price
          </span>
        </div>

        <div className="mt-2.5 space-y-1.5">
          {CLI_ROWS.map((row) => (
            <div key={row.model} className="grid grid-cols-12 items-center gap-1.5">
              <span className="col-span-5 truncate text-fd-foreground">
                {row.rank}. {row.model}
              </span>
              <div className="col-span-4 h-1.5 overflow-hidden rounded-full bg-fd-muted">
                <div
                  className={`h-full rounded-full ${
                    row.best ? 'bg-amber-500' : 'bg-fd-muted-foreground/45'
                  } ${row.bar}`}
                />
              </div>
              <span className="col-span-3 text-right text-fd-muted-foreground">{row.r2}</span>
            </div>
          ))}
        </div>

        <div className="mt-2.5 flex items-center justify-between border-t border-fd-border pt-2 text-[9.5px] text-emerald-600 dark:text-emerald-400">
          <span className="inline-flex items-center gap-1">
            <CheckCircle2 className="size-3" />
            Saved best.dit (DIT\x01)
          </span>
          <span className="text-fd-muted-foreground">277 ms</span>
        </div>
      </div>
    </div>
  );
}

const MCP_TRACE = [
  { method: 'tools/call', target: 'ochreml_dataset_profile', latency: '42 ms' },
  { method: 'tools/call', target: 'ochreml_compare', latency: '277 ms' },
  { method: 'resources/read', target: 'ochreml://catalog/nn', latency: '4 ms' },
];

export function McpBentoVisual() {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute inset-x-0 top-0 h-56 overflow-hidden px-5 pt-5 [mask-image:linear-gradient(to_top,transparent_8%,#000_55%)]"
    >
      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-12">
        {/* JSON-RPC Trace */}
        <div className="sm:col-span-8 rounded-lg border border-fd-border bg-fd-background/90 p-3 font-mono text-[10.5px] shadow-xs transition-transform duration-300 group-hover:-translate-y-0.5">
          <div className="mb-2 flex items-center justify-between text-[10px] text-fd-muted-foreground">
            <span className="inline-flex items-center gap-1.5 text-fd-foreground">
              <Server className="size-3 text-amber-500" />
              JSON-RPC 2.0 · stdio
            </span>
            <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[9.5px] text-emerald-700 dark:text-emerald-400">
              LIVE
            </span>
          </div>
          <div className="space-y-1.5">
            {MCP_TRACE.map((item) => (
              <div
                key={item.target}
                className="flex items-center justify-between rounded border border-fd-border/70 bg-fd-card/70 px-2 py-1"
              >
                <div className="truncate">
                  <span className="text-amber-600 dark:text-amber-400">{item.method}</span>{' '}
                  <span className="text-fd-foreground">{item.target}</span>
                </div>
                <span className="ml-2 shrink-0 text-[9.5px] text-fd-muted-foreground">
                  {item.latency}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Sandbox & Catalog Card */}
        <div className="hidden sm:flex sm:col-span-4 flex-col justify-between rounded-lg border border-fd-border bg-fd-background/90 p-3 font-mono text-[10px] shadow-xs transition-transform duration-300 group-hover:-translate-y-0.5">
          <div className="inline-flex items-center gap-1.5 text-fd-foreground">
            <Lock className="size-3 text-amber-500" />
            <span>--root sandbox</span>
          </div>
          <div className="space-y-1 text-fd-muted-foreground">
            <div className="flex justify-between">
              <span>ML Tools</span>
              <span className="font-semibold text-fd-foreground">9</span>
            </div>
            <div className="flex justify-between">
              <span>Catalogs</span>
              <span className="font-semibold text-fd-foreground">2</span>
            </div>
            <div className="flex justify-between">
              <span>Stdlib only</span>
              <span className="font-semibold text-emerald-600 dark:text-emerald-400">0 deps</span>
            </div>
          </div>
          <div className="inline-flex items-center gap-1 text-[9.5px] text-fd-muted-foreground">
            <ShieldCheck className="size-3 text-emerald-500" />
            Path traversal blocked
          </div>
        </div>
      </div>
    </div>
  );
}

const BACKENDS = [
  { name: 'CPU Rayon', detail: 'Native f64 · SIMD', tag: 'cpu', active: true },
  { name: 'CUDA Multi-GPU', detail: 'Dynamic cuBLAS · FP64', tag: 'cuda:all', active: true },
  { name: 'wgpu Compute', detail: 'Vulkan · Metal · DX12', tag: 'wgpu', active: false },
  { name: 'Google TPU', detail: 'OpenXLA PJRT · StableHLO', tag: 'tpu:0', active: false },
];

export function HardwareBentoVisual() {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute inset-x-0 top-0 h-56 overflow-hidden px-5 pt-5 [mask-image:linear-gradient(to_top,transparent_8%,#000_55%)]"
    >
      <div className="flex items-center justify-between rounded-md border border-fd-border bg-fd-background/90 px-3 py-1.5 font-mono text-[10.5px] shadow-xs">
        <span className="inline-flex items-center gap-1.5 text-fd-foreground">
          <Cpu className="size-3.5 text-amber-500" />
          device=&quot;auto&quot; -&gt; Backend&lt;&apos;a&gt;
        </span>
        <span className="text-fd-muted-foreground">15 shared Rust primitives</span>
      </div>

      <div className="mt-2.5 grid grid-cols-2 gap-2">
        {BACKENDS.map((b) => (
          <div
            key={b.tag}
            className="rounded-lg border border-fd-border bg-fd-background/90 p-2.5 font-mono shadow-xs transition-transform duration-300 group-hover:-translate-y-0.5"
          >
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold text-fd-foreground">{b.name}</span>
              <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[9.5px] text-amber-700 dark:text-amber-400">
                {b.tag}
              </span>
            </div>
            <div className="mt-1 text-[10px] text-fd-muted-foreground">{b.detail}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

export function DitBentoVisual() {
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute inset-x-0 top-0 h-56 overflow-hidden px-5 pt-5 [mask-image:linear-gradient(to_top,transparent_8%,#000_55%)]"
    >
      <div className="rounded-lg border border-fd-border bg-fd-background/90 p-3 font-mono text-[10px] shadow-xs transition-transform duration-300 group-hover:-translate-y-0.5">
        <div className="flex items-center justify-between text-fd-muted-foreground">
          <span className="inline-flex items-center gap-1.5 text-fd-foreground">
            <Database className="size-3 text-amber-500" />
            model.dit
          </span>
          <span>DIT\x01</span>
        </div>

        {/* Hex header bytes */}
        <div className="mt-2.5 grid grid-cols-4 gap-1 text-center text-[10px]">
          {['44', '49', '54', '01'].map((hex) => (
            <div
              key={hex}
              className="rounded border border-amber-500/35 bg-amber-500/10 py-1 font-semibold text-amber-700 dark:text-amber-400"
            >
              0x{hex}
            </div>
          ))}
        </div>

        <div className="mt-2.5 space-y-1 border-t border-fd-border pt-2 text-fd-muted-foreground">
          <div className="flex justify-between">
            <span>Format tags</span>
            <span className="text-fd-foreground">102 additive</span>
          </div>
          <div className="flex justify-between">
            <span>Wheel size</span>
            <span className="text-fd-foreground">~21.8 MB</span>
          </div>
          <div className="flex justify-between">
            <span>Pickle / RCE</span>
            <span className="text-emerald-600 dark:text-emerald-400">None</span>
          </div>
        </div>
      </div>
    </div>
  );
}
