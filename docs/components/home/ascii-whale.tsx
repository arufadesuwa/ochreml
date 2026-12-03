'use client';

import { useState } from 'react';
import { Check, Copy } from 'lucide-react';

const WHALE_SAILS = String.raw`                                  ~<==|
                                 .====|====.
                                ( ..::|::=% (
                                ( ----+---- (              ~<=|
                                 '====|===='             .====|====.
                                    =[#]=               ( ..::|::=% (
                             .========|========.        ( ----+---- (
                            (  ...::: | :::=%# (         '====|===='
                           (  ...:::: | :::%%# (            =[#]=
                           (  --====--+--====- (       .======|======.
                            (  ...::: | :::=%# (      (  ..:::|::=%# (
                             '========|========'     (  ...:::|::%%# (
                          .===========|===========.  (  --====+====- (
                         (  ...::::   |  :::==%#  (  (  ...:::|::%%# (
                        (  ....::::   |  :::==%%# (   (  ..:::|::=%# (
                        (  ---=====---+---=====-- (    '======|======'
                         (  ...::::   |  :::==%#  (           |
                          '===========|==========='           |
                                      |                       |`;

const WHALE_HULL = String.raw`                         _.-''---..###########################..--''-._            _.--.
                      .-'   ..::#########%***************%########::.. ''-._     .' .::/
                    .'   .::###########################################::.  '-._/ .::.'
                   /   .::########%%%%**********************%%%%##########::.   .::/
                  /  .::######%%**====::::::::::::::::::::::====**%%#########::.::.'
                 |  .:#####%*==:::::::::::::::::::::::::::::::===**%%###########::.'
                 | .:#####%*=::::::.......................::::===*%%#############'-.
                 |.:#####%*=:::::.........................::::==*%%############::.'-.
                  \ ':####%*==::::::...............::::::====*****%%###########:::. '. \
                   '. '':###%%***=====================********%%%########:::'      '-'`;

const WAVE_LAYER_1 =
  "  .-'~'-._.-'~'-._.-'~'-._.-'~'-._.-'~'-._.-'~'-._.-'~'-._.-'~'-._.-'~'-._.-'~'-._.-'~'-.";
const WAVE_LAYER_2 =
  "    ~  .-'~'-.  ~  .-'~'-.  ~  .-'~'-.  ~  .-'~'-.  ~  .-'~'-.  ~  .-'~'-.  ~  .-'~'-.  ~";

export function AsciiWhaleArt() {
  return (
    <div className="relative w-full">
      <div
        role="img"
        aria-label="Detailed ASCII art of an ochre whale carrying square-rigged galleon sails gliding smoothly on ocean waves"
        className="overflow-hidden rounded-xl bg-fd-background/65 backdrop-blur-[2px] py-4 px-3 select-none"
      >
        <div className="mx-auto w-fit font-mono font-semibold text-[5.8px] leading-[1.14] sm:text-[8px] md:text-[9.5px] lg:text-[10.5px] tracking-tight">
          <div className="overflow-hidden pt-3">
            <div className="ochre-whale-body translate-y-[4px] drop-shadow-[0_2px_10px_rgba(217,119,6,0.28)]">
              <pre className="text-amber-600 dark:text-amber-400">
                {WHALE_SAILS}
              </pre>
              <pre className="text-fd-foreground">
                {WHALE_HULL}
              </pre>
            </div>
          </div>
          <pre className="ochre-wave-1 relative z-10 -mt-[6px] text-amber-700/85 dark:text-amber-400/85">
            {WAVE_LAYER_1}
          </pre>
          <pre className="ochre-wave-2 relative z-10 text-amber-700/55 dark:text-amber-400/55">
            {WAVE_LAYER_2}
          </pre>
        </div>
      </div>
    </div>
  );
}

export function InstallLine() {
  const [copied, setCopied] = useState(false);
  const cmd = 'uv add ochreml';

  async function copy() {
    try {
      await navigator.clipboard.writeText(cmd);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  }

  return (
    <div className="inline-flex items-center gap-3 rounded-md border border-fd-border bg-fd-card px-3.5 py-2.5 font-mono text-xs sm:text-sm text-fd-foreground">
      <span className="text-amber-600 dark:text-amber-400 select-none">$</span>
      <code>{cmd}</code>
      <button
        type="button"
        onClick={copy}
        aria-label="Copy uv add ochreml command"
        className="ml-1 inline-flex items-center gap-1 text-xs text-fd-muted-foreground hover:text-fd-foreground transition-colors cursor-pointer"
      >
        {copied ? (
          <>
            <Check className="size-3.5 text-teal-600 dark:text-teal-400" />
            <span className="text-teal-600 dark:text-teal-400">Copied</span>
          </>
        ) : (
          <Copy className="size-3.5" />
        )}
      </button>
    </div>
  );
}
