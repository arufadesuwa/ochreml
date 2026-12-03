const CLOUD_CUMULUS = String.raw`      .--.
   .-( .. ).
  (___.__)__)`;

const CLOUD_NIMBUS = String.raw`        _.-''-._
     .-(  ..::  )-.
   .(  ...::::::.. ).
  (____.________.____)`;

const CLOUD_CIRRUS = String.raw`    ~-._   _.-~
  ~--._ '-._  _.-~`;

const CLOUD_TWIN = String.raw`     .-.   .--.
  .-(   ).-(  ).
 (___.__)___.__)`;

const CLOUD_PUFF = String.raw`    .--.
  .( :: ).
 (___.___)`;

const CLOUD_TALL = String.raw`       .--.
     .( .. ).
   .-( :::: )-.
  (____.____.__)`;

interface CloudItem {
  art: string;
  top: string;
  align: 'left' | 'right' | 'center';
  delay: string;
  duration: string;
  tone: string;
}

const BENTO_LEFT_CLOUDS: CloudItem[] = [
  {
    art: CLOUD_CUMULUS,
    top: 'top-[6%]',
    align: 'left',
    delay: '-1s',
    duration: '12s',
    tone: 'text-fd-muted-foreground/45',
  },
  {
    art: CLOUD_CIRRUS,
    top: 'top-[22%]',
    align: 'right',
    delay: '-4.5s',
    duration: '15s',
    tone: 'text-amber-700/35 dark:text-amber-400/30',
  },
  {
    art: CLOUD_NIMBUS,
    top: 'top-[40%]',
    align: 'center',
    delay: '-2.5s',
    duration: '13.5s',
    tone: 'text-fd-muted-foreground/45',
  },
  {
    art: CLOUD_PUFF,
    top: 'top-[60%]',
    align: 'left',
    delay: '-7s',
    duration: '10.5s',
    tone: 'text-fd-muted-foreground/40',
  },
  {
    art: CLOUD_TWIN,
    top: 'top-[78%]',
    align: 'right',
    delay: '-3s',
    duration: '12.5s',
    tone: 'text-amber-700/35 dark:text-amber-400/30',
  },
  {
    art: CLOUD_CIRRUS,
    top: 'top-[91%]',
    align: 'center',
    delay: '-6s',
    duration: '14s',
    tone: 'text-fd-muted-foreground/40',
  },
];

const BENTO_RIGHT_CLOUDS: CloudItem[] = [
  {
    art: CLOUD_TALL,
    top: 'top-[8%]',
    align: 'right',
    delay: '-3s',
    duration: '13s',
    tone: 'text-fd-muted-foreground/45',
  },
  {
    art: CLOUD_PUFF,
    top: 'top-[26%]',
    align: 'left',
    delay: '-6.5s',
    duration: '10s',
    tone: 'text-fd-muted-foreground/40',
  },
  {
    art: CLOUD_TWIN,
    top: 'top-[44%]',
    align: 'right',
    delay: '-1.5s',
    duration: '12s',
    tone: 'text-amber-700/35 dark:text-amber-400/30',
  },
  {
    art: CLOUD_CIRRUS,
    top: 'top-[62%]',
    align: 'center',
    delay: '-5.5s',
    duration: '15.5s',
    tone: 'text-fd-muted-foreground/45',
  },
  {
    art: CLOUD_CUMULUS,
    top: 'top-[79%]',
    align: 'left',
    delay: '-2s',
    duration: '11s',
    tone: 'text-fd-muted-foreground/45',
  },
  {
    art: CLOUD_NIMBUS,
    top: 'top-[90%]',
    align: 'right',
    delay: '-8s',
    duration: '14s',
    tone: 'text-amber-700/35 dark:text-amber-400/30',
  },
];

function CloudGutter({
  side,
  widthClass,
  clouds,
}: {
  side: 'left' | 'right';
  widthClass: string;
  clouds: CloudItem[];
}) {
  return (
    <div
      aria-hidden="true"
      className={`pointer-events-none absolute inset-y-0 ${
        side === 'left' ? 'left-0' : 'right-0'
      } hidden xl:block ${widthClass} overflow-hidden select-none`}
    >
      {clouds.map((cloud, i) => {
        const alignClass =
          cloud.align === 'left'
            ? 'left-2'
            : cloud.align === 'right'
              ? 'right-2'
              : 'left-1/2 -translate-x-1/2';

        return (
          <div key={`${side}-${i}`} className={`absolute ${cloud.top} ${alignClass}`}>
            <pre
              style={{
                animationDelay: cloud.delay,
                animationDuration: cloud.duration,
              }}
              className={`ochre-cloud-drift w-fit font-mono text-[8px] 2xl:text-[9.5px] leading-[1.2] ${cloud.tone}`}
            >
              {cloud.art}
            </pre>
          </div>
        );
      })}
    </div>
  );
}

export function BentoSideClouds() {
  return (
    <>
      <CloudGutter
        side="left"
        widthClass="w-[max(0px,calc((100%-73rem)/2))]"
        clouds={BENTO_LEFT_CLOUDS}
      />
      <CloudGutter
        side="right"
        widthClass="w-[max(0px,calc((100%-73rem)/2))]"
        clouds={BENTO_RIGHT_CLOUDS}
      />
    </>
  );
}
