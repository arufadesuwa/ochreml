'use client';

import { ArrowUpRight } from 'lucide-react';
import { LazyViewport } from '@/components/home/lazy-viewport';
import { MicroSlats } from '@/components/home/micro-slats';

const CLASSIFIED_CHIPS = [
  { label: 'CODENAME', masked: '████████████', reveal: '[SEALED]' },
  { label: 'SURFACE', masked: '█████████', reveal: '[ENCRYPTED]' },
  { label: 'ETA', masked: '████ · 2026', reveal: '[SOON]' },
];

const RUMAH_GADANG_ASCII = String.raw`                                                           ||                                                           
                                      ^                    /\                    ^                                      
                     ^                \\                  /::\                  //                ^                     
                     \\                \\                 /::\                 //                //                     
     ^                \:\             \::\.              /::::\              ./::/             /:/                ^     
      \\              \:::\           \:::::.           /::::::\           .:::::/           /:::/              //      
      \:::\          \%::::::.        /%%:::::.        /%%%%%%%%\        .:::::%%\        .::::::%/          /:::/      
      \::::\..       /###::::::.     /#####::::::.    /::::::::::\    .::::::#####\     .::::::###\       ../::::/      
      /%%:::::::.   /%%%%%%%::::::.  /%%%%%%%%:::::__/%%%%%%%%%%%%\__:::::%%%%%%%%\  .::::::%%%%%%%\   .:::::::%%\      
     /#######::::::./###########::::/#############::/::::::/\::::::\::#############\::::###########\.::::::#######\     
     /%%%%%%%%%%%%:/###%%%%%%%%%%%%/#####%%%%%%%%%%/######/::\######\%%%%%%%%%%#####\%%%%%%%%%%%%###\:%%%%%%%%%%%%\     
    /===##########/========#######/=========######/======/::::\======\######=========\#######========\##########===\    
    /#########%%%/###############/##############/#######/%%%%%%\#######\##############\###############\%%%#########\    
   /============/================/=============/======/::::::::::\======\=============\================\============\   
  /#############/###############/#############/#####/##############\#####\#############\###############\#############\  
  /============/===============/============/=====/------------------\=====\============\===============\============\  
========================================================================================================================
     \   :=:=:=:=:=:=:=:=:=:=:=:=:=:=:=:=:=:=:=:= |  .------------.  | =:=:=:=:=:=:=:=:=:=:=:=:=:=:=:=:=:=:=:=:   /     
      \  |  .---.   .---.   .---.   .---.   .---. |  | :::    ::: |  | .---.   .---.   .---.   .---.   .---.  |  /      
       \ |  |:::|   |:::|   |:::|   |:::|   |:::| |  | :::    ::: |  | |:::|   |:::|   |:::|   |:::|   |:::|  | /       
        \|  |===|   |===|   |===|   |===|   |===| |  |============|  | |===|   |===|   |===|   |===|   |===|  |/        
         |  |:::|   |:::|   |:::|   |:::|   |:::| |  |============|  | |:::|   |:::|   |:::|   |:::|   |:::|  |         
         |==|===|===|===|===|===|===|===|===|===|=|  |============|  |=|===|===|===|===|===|===|===|===|===|==|         
          ||     ||     ||     ||     ||     ||      |============|      ||     ||     ||     ||     ||     ||          
          ||     ||     ||     ||     ||     ||      |============|      ||     ||     ||     ||     ||     ||          
__________||_____||_____||_____||_____||_____||______|____________|______||_____||_____||_____||_____||_____||__________`;

export function ComingSoonTeaser() {
  return (
    <section className="relative z-10 mx-auto max-w-6xl px-4 pb-16 sm:px-6 sm:pb-20">
      {/* Full-width Minangkabau Rumah Gadang perched flush on top of the card */}
      <div
        role="img"
        aria-label="Detailed full-width ASCII art of a traditional six-gonjong Minangkabau Rumah Gadang perched on top of the teaser card"
        className="w-full overflow-hidden select-none -mb-[2px]"
      >
        <pre className="mx-auto w-fit font-mono font-semibold text-[4.8px] sm:text-[8px] md:text-[9.8px] lg:text-[13px] xl:text-[15px] leading-[1.1] text-fd-foreground/90">
          {RUMAH_GADANG_ASCII}
        </pre>
      </div>

      <div className="relative min-h-[24rem] sm:min-h-[27rem] overflow-hidden rounded-xl border border-neutral-800/90 bg-neutral-950 text-white shadow-xl">
        {/* Interactive WebGL2 Fluid Sea of Slats (lazy-mounted when scrolled near viewport) */}
        <LazyViewport className="absolute inset-0">
          <MicroSlats
            preset="swell"
            color="#d97706"
            glintColor="#fef3c7"
            backgroundColor="#09090b"
            slatWidth={10}
            slatHeight={24}
            gap={3}
            roundness={0.75}
            interactive
            cursorStrength={1.2}
            cursorSize={46}
            swirl={0.55}
            trail={1.5}
            lean={0.3}
            intro
          />
        </LazyViewport>

        {/* Soft radial scrim for crisp typography without blocking fluid ripples */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_center,rgba(9,9,11,0.72)_0%,rgba(9,9,11,0.32)_62%,rgba(9,9,11,0.64)_100%)]"
        />

        {/* Clean Mysterious Foreground (pointer-events-none so cursor ripples pass straight through) */}
        <div className="pointer-events-none relative z-10 flex min-h-[24rem] sm:min-h-[27rem] flex-col items-center justify-center p-6 sm:p-10 text-center">
          <div className="mx-auto max-w-2xl">
            <h2 className="text-3xl font-bold tracking-tight text-white sm:text-5xl leading-[1.08] drop-shadow-[0_2px_18px_rgba(0,0,0,0.65)]">
              Something big is coming.
            </h2>
            <p className="mx-auto mt-3.5 max-w-lg text-sm sm:text-base leading-relaxed text-neutral-300">
              Beyond the horizon, the next chapter is already taking shape. Details remain sealed
              until launch.
            </p>

            {/* Redacted hover-interactive pills */}
            <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5 font-mono text-[11px]">
              {CLASSIFIED_CHIPS.map((chip) => (
                <span
                  key={chip.label}
                  className="group/chip pointer-events-auto inline-flex items-center gap-2 rounded-md border border-white/15 bg-black/60 px-3 py-1.5 backdrop-blur-sm transition-colors hover:border-amber-400/50"
                >
                  <span className="text-neutral-400">{chip.label}</span>
                  <span className="text-amber-300/90 group-hover/chip:hidden">{chip.masked}</span>
                  <span className="hidden text-amber-400 group-hover/chip:inline">
                    {chip.reveal}
                  </span>
                </span>
              ))}
            </div>

            <div className="mt-7">
              <a
                href="https://github.com/arufadesuwa/ochreml/releases"
                target="_blank"
                rel="noopener noreferrer"
                className="pointer-events-auto inline-flex items-center gap-1.5 rounded-md border border-white/15 bg-black/60 px-4 py-2 font-mono text-xs font-medium text-white backdrop-blur-sm transition-colors hover:border-amber-400/50 hover:text-amber-300"
              >
                Watch Releases on GitHub
                <ArrowUpRight className="size-3.5" />
              </a>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
