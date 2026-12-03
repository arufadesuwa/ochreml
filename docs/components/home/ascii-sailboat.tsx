const CLOUD_ASCII = String.raw`        .--.                                   .--.
     .-( .. ).                              .-( .. ).
    (___.__)__)                            (___.__)__)`;

const SAILBOAT_ASCII = String.raw`                       |>>~
                       |\
                      /|=\
                     / |%:\
                    / .|%=:)
                   / : |%=.:)
                  / :: |%*=:.)
                 / =-- |%=----)
                / .::: |%*=::..:)
               / .:::: |%=:::...:)
              / .----- |%*==----==)
             / .:::::: |%*=::::...:)
            / .::::::: |%=::::::...:)
           /___________|_____________)
                       |     ____
        __..-----------|----| [] |---.__
       \  ===  o   o   o   o   o   ===  /
        \______________________________/`;

const PHINISI_ASCII = String.raw`                                 |>>>~
                                /|\
                              .' |=\                  |>>~
                            .'  .|%:\                 |\
                          .' .:. |%=:\                |=\
                        .' .: .' |%=::'\              |%:\
                      .' .: .' .:|  .-':)             |%=:\
                    .' .: .' .::.|.-' ::=)            |%=::'\
                  .' .: .' .:: .'|%*=::..:)           |  .-':)
                .' .--.' .---.' .|%=----===)          |.-' ::=)
              .' .: .' .:: .' .::|%*=::... :)         |%*=::..:)
            .' .: .' .:: .' .::::|%=:::....::)        |%=----===)
          .' .--.' .---.' .=====:|%*==----===:)       |%*=::... :)
        .'____.'_____.'__________|_____________)      |___________)
   \._   \                       |                    |  .---------.
      '-._\                      |  .---.  .---.      | | [=]   [=] |
          '---.._________________|__|___|__|___|______|_|___________|__
                \   =====   o    o    o    o    o    o   =====      /
                 \_________________________________________________/`;

export function AsciiSailboatArt() {
  return (
    <div
      role="img"
      aria-label="Detailed animated ASCII art of a sailboat on the left and a traditional seven-sail Phinisi ship on the right gliding along the top of the footer"
      className="relative mx-auto w-full max-w-6xl overflow-hidden pt-6 pb-0 select-none"
    >
      <div className="flex items-end justify-between gap-4">
        {/* Left: Detailed Classic Sailboat */}
        <div className="ml-0 sm:ml-4 md:ml-6 w-fit">
          <pre
            aria-hidden="true"
            className="ochre-cloud-drift w-fit font-mono text-[8px] sm:text-[10px] leading-[1.2] text-fd-muted-foreground/55"
          >
            {CLOUD_ASCII}
          </pre>
          <pre
            aria-hidden="true"
            className="ochre-ship-sail -mt-1 -mb-[2px] w-fit font-mono text-[8px] sm:text-[10px] lg:text-[11px] leading-[1.12] font-semibold text-fd-foreground"
          >
            {SAILBOAT_ASCII}
          </pre>
        </div>

        {/* Right: Detailed 7-Sail Traditional Indonesian Phinisi */}
        <div className="hidden md:block mr-0 lg:mr-4 w-fit">
          <pre
            aria-hidden="true"
            className="ochre-ship-sail [animation-delay:-2.4s] -mb-[2px] w-fit font-mono text-[7.5px] lg:text-[9.5px] leading-[1.12] font-semibold text-amber-700 dark:text-amber-400"
          >
            {PHINISI_ASCII}
          </pre>
        </div>
      </div>
    </div>
  );
}
