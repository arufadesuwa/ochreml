'use client';

import { useState } from 'react';
import Link from 'next/link';
import { ArrowRight, Terminal } from 'lucide-react';
import { OCTOPUS_HEAD, OCTOPUS_TENTACLES } from '@/components/home/octopus-art';

interface McpTentacleNode {
  id: string;
  name: string;
  kind: 'tool' | 'resource';
  shortDesc: string;
  positionClass: string;
  swayClass: string;
  swayDuration: string;
  swayDelay: string;
  request: string;
  response: string;
  latency: string;
}

const MCP_NODES: McpTentacleNode[] = [
  // Left 4 Tentacles (top -> bottom)
  {
    id: 'profile',
    name: 'ochreml_dataset_profile',
    kind: 'tool',
    shortDesc: 'CSV / Parquet schema & NaN profile',
    positionClass: 'lg:top-[28%] lg:left-0 xl:left-2',
    swayClass: 'ochre-tentacle-sway',
    swayDuration: '4.4s',
    swayDelay: '0s',
    request:
      '{"method":"tools/call","params":{"name":"ochreml_dataset_profile","arguments":{"path":"housing.csv"}}}',
    response:
      '{"rows":20640,"cols":10,"missing":207,"numeric":9,"categorical":1,"suggested_task":"regression"}',
    latency: '42 ms',
  },
  {
    id: 'compare',
    name: 'ochreml_compare',
    kind: 'tool',
    shortDesc: 'Zero-glue k-fold AutoML ranking',
    positionClass: 'lg:top-[54%] lg:left-0',
    swayClass: 'ochre-tentacle-sway-alt',
    swayDuration: '5.1s',
    swayDelay: '-1.3s',
    request:
      '{"method":"tools/call","params":{"name":"ochreml_compare","arguments":{"path":"housing.csv","target":"price","cv":5}}}',
    response:
      '{"best":"HistGradientBoostingRegressor","r2":0.9412,"runner_up":"RandomForestRegressor","saved":"best.dit"}',
    latency: '277 ms',
  },
  {
    id: 'train',
    name: 'ochreml_train',
    kind: 'tool',
    shortDesc: 'Fit estimator & emit DIT\\x01',
    positionClass: 'lg:top-[79%] lg:left-2 xl:left-8',
    swayClass: 'ochre-tentacle-sway',
    swayDuration: '4.9s',
    swayDelay: '-2.6s',
    request:
      '{"method":"tools/call","params":{"name":"ochreml_train","arguments":{"model":"Ridge","device":"auto","out":"model.dit"}}}',
    response:
      '{"status":"ok","device":"cpu (Rayon)","train_ms":1.05,"dit_tag":2,"bytes":420}',
    latency: '14 ms',
  },
  {
    id: 'predict',
    name: 'ochreml_predict',
    kind: 'tool',
    shortDesc: 'Batch inference from .dit file',
    positionClass: 'lg:bottom-[-1rem] lg:left-[18%] xl:left-[21%]',
    swayClass: 'ochre-tentacle-sway-alt',
    swayDuration: '5.6s',
    swayDelay: '-0.8s',
    request:
      '{"method":"tools/call","params":{"name":"ochreml_predict","arguments":{"model":"best.dit","input":"test.parquet"}}}',
    response:
      '{"rows_scored":4128,"out":"preds.csv","p50_ms":0.18,"format":"DIT\\\\x01"}',
    latency: '9 ms',
  },
  // Right 4 Tentacles (top -> bottom)
  {
    id: 'device',
    name: 'ochreml_device_info',
    kind: 'tool',
    shortDesc: 'Probe CPU / CUDA / wgpu / TPU',
    positionClass: 'lg:top-[28%] lg:right-0 xl:right-2',
    swayClass: 'ochre-tentacle-sway-alt',
    swayDuration: '4.6s',
    swayDelay: '-1.9s',
    request:
      '{"method":"tools/call","params":{"name":"ochreml_device_info","arguments":{}}}',
    response:
      '{"recommended":"cuda:all","backends":["cpu","cuda:0","cuda:1","wgpu"],"wheel_mb":21.8}',
    latency: '3 ms',
  },
  {
    id: 'verify',
    name: 'ochreml_verify_dit',
    kind: 'tool',
    shortDesc: 'Verify DIT\\x01 header & payload',
    positionClass: 'lg:top-[54%] lg:right-0',
    swayClass: 'ochre-tentacle-sway',
    swayDuration: '5.3s',
    swayDelay: '-0.5s',
    request:
      '{"method":"tools/call","params":{"name":"ochreml_verify_dit","arguments":{"path":"best.dit"}}}',
    response:
      '{"valid":true,"magic":"DIT\\\\x01","tag":66,"estimator":"HistGradientBoostingRegressor","pickle_free":true}',
    latency: '2 ms',
  },
  {
    id: 'eval',
    name: 'ochreml_eval',
    kind: 'tool',
    shortDesc: 'Score R2, RMSE, Accuracy & F1',
    positionClass: 'lg:top-[79%] lg:right-2 xl:right-8',
    swayClass: 'ochre-tentacle-sway-alt',
    swayDuration: '4.7s',
    swayDelay: '-3.1s',
    request:
      '{"method":"tools/call","params":{"name":"ochreml_eval","arguments":{"model":"best.dit","data":"val.csv","target":"price"}}}',
    response:
      '{"r2":0.9412,"rmse":0.241,"mae":0.173,"parity_vs_sklearn":"exact"}',
    latency: '11 ms',
  },
  {
    id: 'catalog',
    name: 'ochreml://catalog/nn',
    kind: 'resource',
    shortDesc: 'Live estimator & nn API catalog',
    positionClass: 'lg:bottom-[-1rem] lg:right-[18%] xl:right-[21%]',
    swayClass: 'ochre-tentacle-sway',
    swayDuration: '5.8s',
    swayDelay: '-2.2s',
    request:
      '{"method":"resources/read","params":{"uri":"ochreml://catalog/nn"}}',
    response:
      '{"modules":42,"layers":["Linear","Conv2d","RoPE","GQA","SwiGLU","LoRA","CausalLM"],"zero_deps":true}',
    latency: '4 ms',
  },
];

export function AiOctopusMcp() {
  const [activeId, setActiveId] = useState<string>(MCP_NODES[1].id);
  const active = MCP_NODES.find((n) => n.id === activeId) ?? MCP_NODES[0];

  return (
    <section className="relative z-10 flex min-h-screen w-full flex-col justify-center overflow-hidden border-t border-fd-border/70 bg-fd-background px-4 py-16 sm:px-6 sm:py-24">
      {/* Subtle deep-sea radial glow behind the giant octopus */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_65%_55%_at_50%_48%,rgba(245,158,11,0.10)_0%,transparent_72%)] dark:bg-[radial-gradient(ellipse_65%_55%_at_50%_48%,rgba(245,158,11,0.13)_0%,transparent_72%)]"
      />

      <div className="relative z-10 mx-auto w-full max-w-[88rem]">
        {/* Header */}
        <div className="mx-auto max-w-3xl text-center">
          <h2 className="text-3xl font-bold tracking-tight text-fd-foreground sm:text-4xl lg:text-5xl">
            One AI brain. Eight tentacles on real ML.
          </h2>
          <p className="mx-auto mt-3 max-w-2xl text-sm sm:text-base leading-relaxed text-fd-muted-foreground">
            Connect Claude, Cursor, or Antigravity directly to OchreML&apos;s zero-dependency MCP
            server. Hover or click any tentacle to inspect the live JSON-RPC call.
          </p>
        </div>

        {/* Full-Screen Monumental Octopus with 8 Independently Animated Tentacles */}
        <div className="relative mx-auto mt-10 w-full max-w-[82rem] lg:pb-12">
          <div
            role="img"
            aria-label="Giant full-screen ASCII octopus with eight independently swaying tentacles controlling OchreML MCP tools"
            className="w-full overflow-hidden py-4 select-none"
          >
            <div className="ochre-whale-body relative mx-auto w-fit font-mono text-[4px] leading-[1.08] font-semibold sm:text-[6.2px] md:text-[7.8px] lg:text-[8.2px] xl:text-[10px] 2xl:text-[11px]">
              {/* Base Head Layer (defines bounding box, sits on top of tentacle roots) */}
              <pre className="relative z-10 text-fd-foreground/85 dark:text-neutral-200/95">
                {OCTOPUS_HEAD}
              </pre>

              {/* 8 Independently Swaying & Hover-Reactive Tentacle Layers */}
              {MCP_NODES.map((node) => {
                const art = OCTOPUS_TENTACLES[node.id];
                if (!art) return null;
                const isSelected = node.id === active.id;

                return (
                  <div
                    key={node.id}
                    aria-hidden="true"
                    style={{
                      transformOrigin: `${art.originX}% ${art.originY}%`,
                      animationDuration: node.swayDuration,
                      animationDelay: node.swayDelay,
                    }}
                    className={`pointer-events-none absolute inset-0 ${node.swayClass}`}
                  >
                    <pre
                      className={`transition-colors duration-300 ${
                        isSelected
                          ? 'text-amber-600 drop-shadow-[0_0_12px_rgba(245,158,11,0.45)] dark:text-amber-400'
                          : 'text-fd-foreground/75 dark:text-neutral-300/85'
                      }`}
                    >
                      {art.body}
                    </pre>
                    <pre
                      className={`pointer-events-none absolute inset-0 transition-colors duration-300 ${
                        isSelected
                          ? 'text-amber-400 drop-shadow-[0_0_10px_rgba(245,158,11,0.75)] dark:text-amber-200'
                          : 'text-amber-600/85 dark:text-amber-400/85'
                      }`}
                    >
                      {art.cups}
                    </pre>
                  </div>
                );
              })}
            </div>
          </div>

          {/* 8 Interactive MCP Nodes anchored directly at the 8 tentacle tips on desktop, grid on mobile */}
          <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:mt-0 lg:block">
            {MCP_NODES.map((node) => {
              const isSelected = node.id === active.id;
              return (
                <button
                  key={node.id}
                  type="button"
                  onClick={() => setActiveId(node.id)}
                  onMouseEnter={() => setActiveId(node.id)}
                  className={`cursor-pointer rounded-lg border px-3 py-2 text-left font-mono backdrop-blur-md transition-all duration-200 lg:absolute lg:w-56 xl:w-60 ${node.positionClass} ${
                    isSelected
                      ? 'z-20 border-amber-500/70 bg-fd-card/95 shadow-[0_0_20px_rgba(245,158,11,0.22)] -translate-y-0.5'
                      : 'z-10 border-fd-border/80 bg-fd-background/85 hover:border-amber-500/45 hover:bg-fd-card/95'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span
                      className={`truncate text-[11px] font-semibold ${
                        isSelected
                          ? 'text-amber-600 dark:text-amber-400'
                          : 'text-fd-foreground'
                      }`}
                    >
                      {node.name}
                    </span>
                    <span className="shrink-0 rounded bg-fd-muted px-1.5 py-0.5 text-[9px] uppercase text-fd-muted-foreground">
                      {node.kind}
                    </span>
                  </div>
                  <p className="mt-0.5 truncate text-[10px] text-fd-muted-foreground">
                    {node.shortDesc}
                  </p>
                </button>
              );
            })}
          </div>
        </div>

        {/* Live JSON-RPC 2.0 Stdio Inspector Strip */}
        <div className="mx-auto mt-8 max-w-5xl rounded-xl border border-fd-border bg-fd-card/90 p-4 sm:p-5 font-mono text-[11px] backdrop-blur-sm">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-fd-border pb-2.5 text-fd-muted-foreground">
            <span className="inline-flex items-center gap-2 font-semibold text-fd-foreground">
              <Terminal className="size-3.5 text-amber-500" />
              $ ochreml mcp --root ./workspace
            </span>
            <div className="flex items-center gap-3">
              <span className="rounded bg-emerald-500/15 px-2 py-0.5 text-[10px] font-semibold text-emerald-700 dark:text-emerald-400">
                200 OK · {active.latency}
              </span>
              <Link
                href="/docs/mcp"
                className="inline-flex items-center gap-1 text-amber-600 hover:underline dark:text-amber-400"
              >
                MCP Docs
                <ArrowRight className="size-3.5" />
              </Link>
            </div>
          </div>

          <div className="mt-3 grid grid-cols-1 gap-2.5 lg:grid-cols-2">
            <div className="rounded-lg border border-fd-border/70 bg-fd-background/80 p-3">
              <div className="mb-1 text-[10px] uppercase tracking-wider text-amber-600 dark:text-amber-400">
                stdin -&gt; {active.name}
              </div>
              <code className="block break-all text-[10.5px] leading-relaxed text-fd-foreground/90">
                {active.request}
              </code>
            </div>
            <div className="rounded-lg border border-fd-border/70 bg-fd-background/80 p-3">
              <div className="mb-1 text-[10px] uppercase tracking-wider text-emerald-600 dark:text-emerald-400">
                stdout &lt;- result
              </div>
              <code className="block break-all text-[10.5px] leading-relaxed text-fd-muted-foreground">
                {active.response}
              </code>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
