'use client';

import { useState } from 'react';
import Link from 'next/link';
import { ArrowRight } from 'lucide-react';

interface RamBenchmarkItem {
  id: string;
  label: string;
  call: string;
  baselineName: string;
  baselineMb: number;
  ochreMb: number;
  ratioLabel: string;
  shape: string;
}

const RAM_BENCHMARKS: RamBenchmarkItem[] = [
  {
    id: 'mlp',
    label: 'Sequential MLP',
    call: 'Sequential.fit(X, y)',
    baselineName: 'PyTorch',
    baselineMb: 86.23,
    ochreMb: 0.19,
    ratioLabel: '454x less RAM',
    shape: '(1024, 32)',
  },
  {
    id: 'conv2d',
    label: 'Conv2d + BN',
    call: 'Conv2d+BN+Pool (fwd+bwd)',
    baselineName: 'PyTorch',
    baselineMb: 11.91,
    ochreMb: 0.67,
    ratioLabel: '17.8x less RAM',
    shape: '(48, 3, 16, 16)',
  },
  {
    id: 'agglo',
    label: 'Agglomerative',
    call: 'AgglomerativeClustering().fit(X)',
    baselineName: 'scikit-learn',
    baselineMb: 3.18,
    ochreMb: 0.06,
    ratioLabel: '53.0x less RAM',
    shape: '(400, 8)',
  },
  {
    id: 'spectral',
    label: 'SpectralClustering',
    call: 'SpectralClustering().fit(X)',
    baselineName: 'scikit-learn',
    baselineMb: 3.63,
    ochreMb: 0.01,
    ratioLabel: '~0 MB heap spike',
    shape: '(350, 8)',
  },
];

const SNOW_LAYER = String.raw`                                   ^                                                                              
                                  /:\                                                                             
                                //. :\\                                                                           
                               / . .\\/\                                                                          
                              / . . .\:/\\                                                                        
                            // . . . \\:/:\                                                                       
                           /. . . . . \  /:\\                                                                     
                          /. . . . . .     :/\       /\                                                           
                            . . . .                 /                                                             
                                                   /                                                              
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  `;

const MOUNTAIN_LAYER = String.raw`                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                       #%                                                                         
                                      |%#\%                                                                       
                 ^      ///         ::\%\#%%#:\      #%\                                                          
                /-\    /#::-::/:-:::/-|\%%#%%::\\   -/#%\                                                         
               //\\\ //%%-::/:-:::/-::\%#%%#\-/::\/://%#\\                                                        
              /:::\\-%%#%:/:-:::/-:::|#%%#%\#:::-:/:/#%\#%\\                                                      
             /::-:\%%#%%\:-:::/-::::/\%#%%\%%:-:/::-/%\%%#%%\                                                     
            /:-:/:\#%%#\%:::/-::::/:||%%#\%#%:/::-::/\%#%%#\%\ ^                                                  
          //-:/::-\###\##:/-::::/:::\###\####::-::/:/#####\###-#\                                                 
         /-./..-../\#\###-..../....-|##\#####-../.-./####\#####\#\\                                               
        /./..-../.-\\####.../....-/.\#\#####\./.-.../###\#####\####\                                              
      ///..-../.-..\#####./....-/...|\#####\#.-.../-/##\#####\#####\\\                                            
     //..-../.-.../\####\....-/...-.\#####\##.../-.//#\#####\#####\###\\                                          
    /:.:.:.:.:.:.:.:\#%#%:.:.:.:.:.:|#%#%#%#%:.:.:./%#%#%#%#%#%#%#%#%#%#\\                                        
   /.:.:.:.:.:.:.:.:\#%#%:.:.:.:.:.:\#%#%#%#%:.:.:./%#%#%#%#%#%#%#%#%#%#%#                                        `;

const HILL_LAYER = String.raw`                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                           .-.                    
                                                                                      _.-'' .:'-._   .-.          
                                                                                 _.-'' ..::::===: '-' .:'-._      
                                                                              .-'  ..::::::::====:::..:::=='-._   
                                                                            -'  ..:::::::::::=======::::::====='-'`;

const AMBIENT_LAYER = String.raw`                                                                                                                  
                                                                                                                  
                                                                      v                                           
                                                             v                                                    
                                                                                                                  
                                                                  v                                               
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  
                                                                                                                  `;

const MOBILE_HILL_ASCII = String.raw`               .-.                    
          _.-'' .:'-._   .-.          
     _.-'' ..::::===: '-' .:'-._      
  .-'  ..::::::::====:::..:::=='-._   
-'  ..:::::::::::=======::::::====='-'`;

function cropCols(ascii: string, maxCols: number): string {
  return ascii
    .split('\n')
    .map((line) => line.slice(0, maxCols))
    .join('\n');
}

const MOBILE_MOUNTAIN_LAYER = cropCols(MOUNTAIN_LAYER, 75);
const MOBILE_SNOW_LAYER = cropCols(SNOW_LAYER, 75);

function formatMb(mb: number): string {
  return mb <= 0.01 ? '<0.01 MB' : `${mb.toFixed(2)} MB`;
}

function formatAxisMb(mb: number): string {
  if (mb === 0) return '0 MB';
  return mb >= 10 ? `${Math.round(mb)} MB` : `${mb.toFixed(1)} MB`;
}

export function RamMountainPlot() {
  const [selectedId, setSelectedId] = useState<string>(RAM_BENCHMARKS[0].id);
  const current = RAM_BENCHMARKS.find((b) => b.id === selectedId) ?? RAM_BENCHMARKS[0];
  const yTicks = [1, 0.75, 0.5, 0.25, 0].map((f) => current.baselineMb * f);

  return (
    <section className="relative z-10 mx-auto max-w-6xl px-4 py-12 sm:px-6 sm:py-16">
      {/* Header + Benchmark Selector */}
      <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
        <div>
          <p className="font-mono text-xs uppercase tracking-[0.18em] text-amber-600 dark:text-amber-400">
            Peak RAM Delta · CPU 4-Core (v0.3.7)
          </p>
          <h2 className="mt-1.5 text-2xl font-bold tracking-tight text-fd-foreground sm:text-3xl">
            A mountain of RAM vs. a gentle ochre hill
          </h2>
        </div>

        <div
          role="tablist"
          aria-label="Select RAM benchmark"
          className="flex flex-wrap gap-1.5 font-mono text-[11px]"
        >
          {RAM_BENCHMARKS.map((item) => {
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

      {/* Unified Open-Canvas Panoramic Elevation Plot */}
      <div className="mt-8">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-fd-muted-foreground">
          <span>
            <span className="font-semibold text-fd-foreground">{current.call}</span> · shape{' '}
            {current.shape}
          </span>
          <span>lower peak RAM delta is better</span>
        </div>

        <div className="grid grid-cols-[3.5rem_1fr] gap-x-3 sm:grid-cols-[4.5rem_1fr]">
          {/* Vertical Y-Axis Tick Labels */}
          <div className="flex flex-col justify-between pt-2 pb-1 text-right font-mono text-[10px] text-fd-muted-foreground">
            {yTicks.map((val, idx) => (
              <span key={idx}>{formatAxisMb(val)}</span>
            ))}
          </div>

          {/* Shared Plot Area */}
          <div>
            <div className="relative border-b-2 border-l-2 border-fd-foreground/25 pt-6">
              {/* Continuous Horizontal Dashed Gridlines */}
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-0 flex flex-col justify-between"
              >
                <span className="w-full border-t border-dashed border-fd-border/70" />
                <span className="w-full border-t border-dashed border-fd-border/70" />
                <span className="w-full border-t border-dashed border-fd-border/70" />
                <span className="w-full border-t border-dashed border-fd-border/70" />
                <span className="w-full border-t border-transparent" />
              </div>

              {/* Dynamic Callouts anchored above the Snow-Capped Summit and the Ochre Hill */}
              <div className="pointer-events-none absolute inset-x-0 top-2 z-30 flex items-center justify-center sm:justify-start sm:pl-[25%]">
                <span className="rounded border border-rose-500/35 bg-fd-background/90 px-2 py-0.5 font-mono text-[10px] font-semibold text-rose-700 shadow-xs backdrop-blur-[2px] dark:text-rose-400 sm:text-xs">
                  {current.baselineName}: {formatMb(current.baselineMb)}
                </span>
              </div>

              <div className="pointer-events-none absolute bottom-[24%] left-1/2 z-30 flex -translate-x-1/2 flex-col items-center gap-1 text-center font-mono sm:right-[7%] sm:bottom-[30%] sm:left-auto sm:translate-x-0">
                <span className="rounded bg-amber-500/20 px-2 py-0.5 text-[10px] font-bold text-amber-700 backdrop-blur-[2px] dark:text-amber-300 sm:text-xs">
                  {current.ratioLabel}
                </span>
                <span className="rounded border border-fd-border bg-fd-background/95 px-2 py-0.5 text-[10px] font-semibold text-fd-foreground sm:text-xs">
                  ochreml: {formatMb(current.ochreMb)}
                </span>
                <span
                  aria-hidden="true"
                  className="text-[10px] leading-none text-amber-600 dark:text-amber-400"
                >
                  |
                </span>
              </div>

              {/* Mobile (< sm): Ochre Hill nested directly inside the base of the towering RAM Mountain */}
              <div
                role="img"
                aria-label={`Mobile elevation plot showing a small ochre hill for OchreML (${formatMb(current.ochreMb)}) nested inside the base of a towering mountain for ${current.baselineName} (${formatMb(current.baselineMb)})`}
                className="relative z-10 w-full overflow-hidden pt-2 select-none -mb-[2px] sm:hidden"
              >
                <div className="relative mx-auto w-fit font-mono text-[6px] leading-[1.12] font-semibold">
                  <pre className="text-fd-foreground/55 dark:text-neutral-400/75">
                    {MOBILE_MOUNTAIN_LAYER}
                  </pre>
                  <pre
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-0 text-fd-foreground drop-shadow-[0_0_8px_rgba(255,255,255,0.2)]"
                  >
                    {MOBILE_SNOW_LAYER}
                  </pre>
                  <pre
                    aria-hidden="true"
                    className="pointer-events-none absolute bottom-0 left-1/2 z-20 -translate-x-1/2 text-amber-600 drop-shadow-[0_0_10px_rgba(245,158,11,0.5)] dark:text-amber-400"
                  >
                    {MOBILE_HILL_ASCII}
                  </pre>
                </div>
              </div>

              {/* Desktop (sm+): Unified 4-Color Side-by-Side Panoramic Alpine Mountain + Sunlit Ochre Hill */}
              <div
                role="img"
                aria-label={`Panoramic ASCII elevation plot comparing a towering snow-capped mountain for ${current.baselineName} (${formatMb(current.baselineMb)}) against a small sunlit ochre hill for OchreML (${formatMb(current.ochreMb)})`}
                className="relative z-10 hidden w-full overflow-hidden pt-2 select-none -mb-[2px] sm:block"
              >
                <div className="relative mx-auto w-fit font-mono text-[7.2px] leading-[1.12] font-semibold md:text-[9px] lg:text-[11.5px] xl:text-[13.2px]">
                  {/* Layer 1: Sculpted Granite Massif (defines layout height/width) */}
                  <pre className="text-fd-foreground/65 dark:text-neutral-400/85">
                    {MOUNTAIN_LAYER}
                  </pre>

                  {/* Layer 2: Sunlit Snow-Capped Summit */}
                  <pre
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-0 text-fd-foreground drop-shadow-[0_0_8px_rgba(255,255,255,0.2)]"
                  >
                    {SNOW_LAYER}
                  </pre>

                  {/* Layer 3: Glowing Sunlit Ochre Hill */}
                  <pre
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-0 text-amber-600 drop-shadow-[0_0_10px_rgba(245,158,11,0.35)] dark:text-amber-400"
                  >
                    {HILL_LAYER}
                  </pre>

                  {/* Layer 4: High-Altitude Birds & Valley Pine Trees */}
                  <pre
                    aria-hidden="true"
                    className="pointer-events-none absolute inset-0 text-fd-muted-foreground/85"
                  >
                    {AMBIENT_LAYER}
                  </pre>
                </div>
              </div>
            </div>

            {/* X-Axis Labels */}
            <div className="mt-2.5 flex items-center justify-center gap-4 font-mono text-xs sm:hidden">
              <span className="font-semibold text-fd-muted-foreground">
                {current.baselineName} (outer)
              </span>
              <span className="text-fd-border">·</span>
              <span className="font-bold text-amber-600 dark:text-amber-400">
                ochreml (inner)
              </span>
            </div>
            <div className="mt-2.5 hidden grid-cols-12 text-center font-mono text-xs sm:grid">
              <div className="col-span-7 font-semibold text-fd-muted-foreground">
                {current.baselineName}
              </div>
              <div className="col-span-5 font-bold text-amber-600 dark:text-amber-400">
                ochreml
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Footer note */}
      <div className="mt-6 flex flex-wrap items-center justify-between gap-3 font-mono text-[11px] text-fd-muted-foreground">
        <span>Zero-copy PyO3 buffers · Native Rust memory layout · No Python heap bloat</span>
        <Link
          href="/docs/core/explanation/benchmarks"
          className="inline-flex items-center gap-1 font-medium text-amber-600 hover:underline dark:text-amber-400"
        >
          Inspect Memory Benchmarks
          <ArrowRight className="size-3.5" />
        </Link>
      </div>
    </section>
  );
}
