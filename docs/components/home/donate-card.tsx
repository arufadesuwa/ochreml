import { ArrowUpRight, Heart } from 'lucide-react';
import { Dither } from '@/components/home/dither';
import { LazyViewport } from '@/components/home/lazy-viewport';

const CASTLE_ASCII = String.raw`                            |>~
                      _   _   _   _
                     | |_| |_| |_| |
                     |_____________|
     _   _   _        |  ::   ::  |        _   _   _
    | |_| |_| |       |  ||   ||  |       | |_| |_| |
    |_________|       |  :::::::  |       |_________|
     | ::|:: |  _   _ |  ::===::  | _   _  | ::|:: |
     | ::::: |_| |_| ||           || |_| |_| ::::: |
     | ::|:: |________|   .---.   |________| ::|:: |
     | ::::: | ::[]:: |  /#####\  | ::[]:: | ::::: |
     | ::::: | :::::: |  |#####|  | :::::: | ::::: |
    _|_______|________|__|#####|__|________|_______|_`;

const SUPPORT_STATS = [
  { label: 'License', value: 'MIT OR Apache-2.0' },
  { label: 'Corporate backing', value: 'None (Indie)' },
  { label: 'Runtime deps', value: '0 packages' },
  { label: 'Tip jar', value: 'trakteer.id/arufafa' },
];

export function DonateCard() {
  return (
    <section className="relative z-10 mx-auto max-w-6xl px-4 pb-10 sm:px-6 sm:pb-14">
      {/* ASCII Castle perched flush on the right top edge of the Donate card */}
      <div
        role="img"
        aria-label="ASCII art of a stone castle perched on top of the support card"
        className="ml-auto mr-3 sm:mr-6 w-fit max-w-full overflow-hidden select-none -mb-[2px]"
      >
        <pre className="font-mono text-[7px] sm:text-[9px] md:text-[10px] leading-[1.14] font-semibold text-fd-foreground/85">
          {CASTLE_ASCII}
        </pre>
      </div>

      <div className="group relative overflow-hidden rounded-xl bg-fd-card [box-shadow:0_0_0_1px_rgba(0,0,0,.04),0_2px_4px_rgba(0,0,0,.05),0_12px_24px_rgba(0,0,0,.05)] dark:[box-shadow:0_-20px_80px_-20px_#ffffff1f_inset] dark:[border:1px_solid_rgba(255,255,255,.1)]">
        {/* Subtle Bayer Dither glow matching the Hero shader (lazy-mounted on scroll) */}
        <LazyViewport className="pointer-events-none absolute inset-0">
          <Dither
            pattern="glow"
            colors={['#78716c', '#b45309', '#f59e0b']}
            dotSize={2}
            intensity={0.35}
            speed={0.45}
            interactive={false}
            className="pointer-events-none opacity-12 dark:opacity-18 [mask-image:linear-gradient(to_left,#000_0%,transparent_72%)]"
          />
        </LazyViewport>

        <div className="relative z-10 grid grid-cols-1 items-center gap-8 p-6 sm:p-8 lg:grid-cols-12 lg:p-10">
          {/* Left: Editorial copy + monochrome-first CTA matching Hero */}
          <div className="lg:col-span-7">
            <p className="inline-flex items-center gap-2 font-mono text-xs uppercase tracking-[0.18em] text-amber-600 dark:text-amber-400">
              <Heart className="size-3.5" />
              Sponsor &amp; Donate · Independent Open Source
            </p>
            <h2 className="mt-2.5 text-2xl font-bold tracking-tight text-fd-foreground sm:text-3xl">
              Keep the sails up.
            </h2>
            <p className="mt-2.5 max-w-xl text-sm sm:text-base leading-relaxed text-fd-muted-foreground">
              OchreML is built and maintained independently with zero corporate backing. If this
              21.8 MB wheel saves your team compute time, fuel the next release on Trakteer (＾▽＾)
            </p>

            <div className="mt-6 flex flex-wrap items-center gap-3">
              <a
                href="https://trakteer.id/arufafa/tip"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-2 rounded-md bg-fd-foreground px-4 py-2.5 text-sm font-medium text-fd-background transition-opacity hover:opacity-90"
              >
                <img
                  src="/trakteer-logo.png"
                  alt=""
                  aria-hidden="true"
                  className="size-4 rounded-[3px] object-cover"
                />
                Donate on Trakteer
                <ArrowUpRight className="size-4" />
              </a>

              <a
                href="https://github.com/arufadesuwa/ochreml"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-2 rounded-md border border-fd-border bg-fd-background/80 px-4 py-2.5 font-mono text-xs sm:text-sm text-fd-muted-foreground transition-colors hover:text-fd-foreground hover:border-amber-500/40"
              >
                <span className="text-fd-foreground">Star on GitHub</span>
                <ArrowUpRight className="size-3.5" />
              </a>
            </div>
          </div>

          {/* Right: Clean Bento-style metadata panel */}
          <div className="lg:col-span-5">
            <div className="rounded-lg border border-fd-border bg-fd-background/85 p-4 font-mono text-xs backdrop-blur-[2px] transition-transform duration-300 group-hover:-translate-y-0.5">
              <div className="mb-3 flex items-center justify-between border-b border-fd-border pb-2 text-[11px] text-fd-muted-foreground">
                <span className="inline-flex items-center gap-2">
                  <img
                    src="/trakteer-logo.png"
                    alt="Trakteer"
                    className="size-4 rounded-[3px] object-cover"
                  />
                  <span>ochreml · FUNDING.yml</span>
                </span>
                <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-700 dark:text-amber-400">
                  100% OSS
                </span>
              </div>
              <div className="space-y-2">
                {SUPPORT_STATS.map((item) => (
                  <div key={item.label} className="flex items-center justify-between gap-4">
                    <span className="text-fd-muted-foreground">{item.label}</span>
                    <span className="text-right font-medium text-fd-foreground">{item.value}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
