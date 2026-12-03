import type { Metadata } from 'next';
import Link from 'next/link';
import {
  ArrowRight,
  Bot,
  Brain,
  Cpu,
  HardDrive,
  Terminal,
  Zap,
} from 'lucide-react';
import { AiOctopusMcp } from '@/components/home/ai-octopus-mcp';
import { BentoSideClouds } from '@/components/home/ascii-clouds';
import { AsciiSailboatArt } from '@/components/home/ascii-sailboat';
import { AsciiWhaleArt, InstallLine } from '@/components/home/ascii-whale';
import { BentoCard, BentoGrid } from '@/components/home/bento-grid';
import {
  CliBentoVisual,
  CoreBentoVisual,
  DitBentoVisual,
  HardwareBentoVisual,
  McpBentoVisual,
  NnBentoVisual,
} from '@/components/home/bento-visuals';
import { ComingSoonTeaser } from '@/components/home/coming-soon-teaser';
import { Dither } from '@/components/home/dither';
import { DonateCard } from '@/components/home/donate-card';
import { FitBenchmarkBar } from '@/components/home/fit-benchmark-bar';
import { FlickeringGrid } from '@/components/home/flickering-grid';
import { FooterGlyphMatrix } from '@/components/home/glyph-matrix';
import { RamMountainPlot } from '@/components/home/ram-mountain-plot';

export const metadata: Metadata = {
  title: 'OchreML — Heavyweight ML, Without the Weight',
  description:
    '63 Scikit-Learn estimators, Rust autograd in ochreml.nn, a zero-Python CLI, and a pure-stdlib MCP server compiled into one 21.8 MB wheel.',
};

const BENTO_FEATURES = [
  {
    Icon: Cpu,
    name: 'ochreml Core — 63 Classical ML Estimators',
    description:
      '1-line Scikit-Learn migration with 100% CPU win rate (62/62), 4.03x median speedup, 0.61 ms PEP 562 cold import, and 100M-row streaming.',
    href: '/docs/core',
    cta: 'Explore Classical ML',
    className: 'col-span-3 lg:col-span-2',
    background: <CoreBentoVisual />,
  },
  {
    Icon: Brain,
    name: 'ochreml.nn',
    description:
      'Zero-GIL Sequential.fit(), Conv2d without cuDNN, RNN/GRU/LSTM, and CausalLM + LoRA. Up to 80.2x vs PyTorch CUDA.',
    href: '/docs/nn',
    cta: 'Explore Deep Learning',
    className: 'col-span-3 lg:col-span-1',
    background: <NnBentoVisual />,
  },
  {
    Icon: Terminal,
    name: 'ochreml CLI',
    description:
      'Profile CSV/Parquet, run CV AutoML with compare, verify .dit binaries, and serve HTTP /predict without writing Python.',
    href: '/docs/cli',
    cta: 'Explore CLI',
    className: 'col-span-3 lg:col-span-1',
    background: <CliBentoVisual />,
  },
  {
    Icon: Bot,
    name: 'ochreml mcp',
    description:
      'Zero-dependency JSON-RPC 2.0 MCP server over stdio with 9 ML tools, 2 live API catalogs, and strict --root containment.',
    href: '/docs/mcp',
    cta: 'Connect AI Agents',
    className: 'col-span-3 lg:col-span-2',
    background: <McpBentoVisual />,
  },
  {
    Icon: Zap,
    name: '4 Hardware Backends',
    description:
      '15 shared Rust primitives across CPU Rayon, CUDA Multi-GPU, wgpu, and Google Cloud TPU PJRT with automatic fallback.',
    href: '/docs/core/guides/hardware-acceleration',
    cta: 'Hardware Guide',
    className: 'col-span-3 lg:col-span-2',
    background: <HardwareBentoVisual />,
  },
  {
    Icon: HardDrive,
    name: '.dit Binary Persistence',
    description:
      'Custom DIT\\x01 binary format with 102 additive tags, zero pickle RCE surface, and one ~21.8 MB zero-dependency wheel.',
    href: '/docs/core/explanation/dit-format',
    cta: 'Read .dit Spec',
    className: 'col-span-3 lg:col-span-1',
    background: <DitBentoVisual />,
  },
];

export default function HomePage() {
  return (
    <main className="relative flex-1 bg-fd-background text-fd-foreground">
      <div className="ochre-scroll-progress" aria-hidden="true" />

      {/* HERO: ASCII ART WHALE + BAYER DITHER WAVES */}
      <section className="relative isolate overflow-hidden flex min-h-[calc(100vh-4rem)] flex-col justify-center border-b border-fd-border px-4 py-12 sm:px-6 sm:py-16">
        <Dither
          pattern="waves"
          colors={['#78716c', '#b45309', '#f59e0b']}
          dotSize={2}
          intensity={0.42}
          speed={0.75}
          interactive={false}
          className="-z-10 opacity-22 dark:opacity-28"
        />

        <div className="mx-auto flex w-full max-w-5xl flex-col justify-center">
          <AsciiWhaleArt />

          <div className="mt-10 grid grid-cols-1 items-end gap-8 border-t border-fd-border pt-8 lg:grid-cols-12">
            <div className="lg:col-span-7">
              <p className="font-mono text-xs uppercase tracking-[0.18em] text-amber-600 dark:text-amber-400">
                OchreML v0.3.7 · Rust + PyO3
              </p>
              <h1 className="mt-2 text-4xl font-bold tracking-tight text-fd-foreground sm:text-5xl lg:text-6xl leading-[1.05]">
                Heavyweight ML, without the weight.
              </h1>
            </div>

            <div className="lg:col-span-5 flex flex-col items-start gap-4">
              <p className="text-sm sm:text-base text-fd-muted-foreground leading-relaxed">
                63 Classical ML estimators, <code className="text-fd-foreground">ochreml.nn</code> deep learning, a zero-Python CLI, and a pure-stdlib MCP server — in one 21.8 MB wheel.
              </p>
              <div className="flex flex-wrap items-center gap-3">
                <Link
                  href="/docs/core"
                  className="inline-flex items-center gap-2 rounded-md bg-fd-foreground px-4 py-2.5 text-sm font-medium text-fd-background transition-opacity hover:opacity-90"
                >
                  Read the Docs
                  <ArrowRight className="size-4" />
                </Link>
                <InstallLine />
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* AFTER HERO -> BEFORE OCTOPUS: FLICKERING GRID + SIDE CLOUDS */}
      <div className="relative overflow-hidden">
        <FlickeringGrid
          squareSize={4}
          gridGap={12}
          flickerChance={0.22}
          color="#b45309"
          maxOpacity={0.14}
          className="pointer-events-none absolute inset-0 z-0 [mask-image:linear-gradient(to_bottom,transparent_0%,#000_5%,#000_95%,transparent_100%)]"
        />
        <BentoSideClouds />

        <section className="relative z-10 mx-auto max-w-6xl px-4 py-16 sm:px-6 sm:py-24">
          <div className="mb-10 flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
            <div>
              <p className="font-mono text-xs uppercase tracking-[0.18em] text-amber-600 dark:text-amber-400">
                Everything in one wheel
              </p>
              <h2 className="mt-1.5 text-2xl font-bold tracking-tight text-fd-foreground sm:text-3xl">
                Classical ML, Deep Learning, CLI &amp; MCP
              </h2>
            </div>
            <div className="flex flex-wrap gap-2 font-mono text-[11px] text-fd-muted-foreground">
              <span className="rounded-md border border-fd-border bg-fd-card px-2.5 py-1">
                0.61 ms import
              </span>
              <span className="rounded-md border border-fd-border bg-fd-card px-2.5 py-1">
                62/62 CPU wins
              </span>
              <span className="rounded-md border border-fd-border bg-fd-card px-2.5 py-1">
                ~21.8 MB · 0 deps
              </span>
            </div>
          </div>

          <BentoGrid>
            {BENTO_FEATURES.map((feature) => (
              <BentoCard key={feature.name} {...feature} />
            ))}
          </BentoGrid>
        </section>

        {/* FIT TIME BENCHMARK BAR WITH SWINGING ASCII MONKEYS */}
        <FitBenchmarkBar />

        {/* PEAK RAM DELTA PLOT: TOWERING MOUNTAIN VS GENTLE OCHRE HILL */}
        <RamMountainPlot />
      </div>

      {/* FULL-SCREEN GIANT AI OCTOPUS CONTROLLING 8 MCP TOOLS */}
      <AiOctopusMcp />

      {/* AFTER OCTOPUS -> FOOTER: SIDE CLOUDS + DONATE + COMING SOON + SHIPS */}
      <div className="relative overflow-hidden">
        <BentoSideClouds />

        {/* DONATE / SUPPORT OPEN SOURCE */}
        <DonateCard />

        {/* CLASSIFIED TEASER WITH RUMAH GADANG + INTERACTIVE MICROSLATS */}
        <ComingSoonTeaser />

        {/* EPILOGUE: SAILING SHIPS SITTING ON TOP OF FOOTER */}
        <section className="relative z-10 px-4 pt-4 pb-0 sm:px-6">
          <AsciiSailboatArt />
        </section>
      </div>

      {/* FOOTER WITH GLYPH MATRIX */}
      <footer className="relative overflow-hidden border-t border-fd-border px-4 py-12 sm:px-6">
        <FooterGlyphMatrix />
        <div className="relative z-10 mx-auto flex max-w-6xl flex-col items-center justify-between gap-4 sm:flex-row font-mono text-xs text-fd-muted-foreground">
          <span>OchreML v0.3.7 (＾▽＾) · MIT OR Apache-2.0</span>
          <div className="flex flex-wrap items-center gap-5">
            <Link href="/docs/core/explanation/benchmarks" className="hover:text-fd-foreground">
              Benchmarks
            </Link>
            <Link href="/docs/core/explanation/dit-format" className="hover:text-fd-foreground">
              .dit Spec
            </Link>
            <Link href="/llms.txt" className="hover:text-fd-foreground">
              llms.txt
            </Link>
            <a
              href="https://github.com/arufadesuwa/ochreml"
              target="_blank"
              rel="noopener noreferrer"
              className="hover:text-fd-foreground"
            >
              GitHub
            </a>
            <a
              href="https://trakteer.id/arufafa/tip"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 text-fd-foreground hover:underline"
            >
              <img
                src="/trakteer-logo.png"
                alt=""
                aria-hidden="true"
                className="size-3.5 rounded-[3px] object-cover"
              />
              Donate
            </a>
          </div>
        </div>
      </footer>
    </main>
  );
}
