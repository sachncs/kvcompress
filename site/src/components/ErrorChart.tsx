import { useEffect, useMemo, useRef, useState } from 'react';
import { series, type Point, type SeriesKey } from '../lib/results';

/*
 * Reconstruction error against compression ratio, one line per method.
 * Identity is never colour alone: each series has its own marker shape, a
 * legend, and a direct label at its line end. Hovering or focusing a marker
 * shows its exact values; the table view lists every point.
 */

const PAD = { top: 16, right: 76, bottom: 44, left: 50 };
const ORDER: SeriesKey[] = ['jolt', 'int', 'low'];

function Marker({ kind, x, y, size = 5 }: { kind: SeriesKey; x: number; y: number; size?: number }) {
  if (kind === 'int') {
    return <rect x={x - size} y={y - size} width={size * 2} height={size * 2} rx={1.5} />;
  }
  if (kind === 'low') {
    const h = size * 1.15;
    return <path d={`M${x},${y - h} L${x + h},${y + h * 0.8} L${x - h},${y + h * 0.8} Z`} />;
  }
  return <circle cx={x} cy={y} r={size} />;
}

export function MarkerSwatch({ kind }: { kind: SeriesKey }) {
  return (
    <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true" style={{ fill: series[kind].color }}>
      <Marker kind={kind} x={7} y={7} size={4.5} />
    </svg>
  );
}

function describe(point: Point): string {
  const memory = point.label.includes('=')
    ? `JoLT at ${point.label.split('=')[1]}'s exact memory`
    : point.label;
  return `${memory}: ${point.ratio.toFixed(2)}x smaller, error ${point.error.toFixed(3)}`;
}

/** Width of the chart's container in CSS pixels, so SVG text renders at its true size. */
function useWidth(fallback: number) {
  const ref = useRef<HTMLElement | null>(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const node = ref.current;
    if (!node) return;
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setWidth(Math.round(entry.contentRect.width));
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, []);
  return { ref, width };
}

export function ErrorChart({ data, caption }: { data: Point[]; caption: string }) {
  const [active, setActive] = useState<Point | null>(null);
  const { ref, width: WIDTH } = useWidth(640);
  const HEIGHT = Math.max(260, Math.min(360, Math.round(WIDTH * 0.55)));

  const scale = useMemo(() => {
    const ratios = data.map((p) => p.ratio);
    const lo = Math.log2(Math.min(...ratios) * 0.9);
    const hi = Math.log2(Math.max(...ratios) * 1.08);
    const top = Math.ceil(Math.max(...data.map((p) => p.error)) * 10) / 10;
    return {
      x: (ratio: number) => PAD.left + ((Math.log2(ratio) - lo) / (hi - lo)) * (WIDTH - PAD.left - PAD.right),
      y: (error: number) => PAD.top + (1 - error / top) * (HEIGHT - PAD.top - PAD.bottom),
      top,
    };
  }, [data, WIDTH, HEIGHT]);

  const yTicks = Array.from({ length: Math.round(scale.top / 0.1) + 1 }, (_, i) => i * 0.1).filter(
    (_, i, all) => all.length <= 6 || i % 2 === 0,
  );
  const xTicks = [2, 3, 4, 6, 8].filter((t) => scale.x(t) >= PAD.left && scale.x(t) <= WIDTH - PAD.right);

  return (
    <figure className="relative" ref={ref}>
      <svg
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        className="h-auto w-full"
        role="img"
        aria-label={caption}
        onMouseLeave={() => setActive(null)}
      >
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={PAD.left} x2={WIDTH - PAD.right} y1={scale.y(t)} y2={scale.y(t)} stroke="var(--line)" />
            <text x={PAD.left - 10} y={scale.y(t)} dy="0.32em" textAnchor="end" className="fill-subtle text-[11px]">
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        {xTicks.map((t) => (
          <text key={t} x={scale.x(t)} y={HEIGHT - PAD.bottom + 20} textAnchor="middle" className="fill-subtle text-[11px]">
            {t}x
          </text>
        ))}
        <text x={PAD.left + (WIDTH - PAD.left - PAD.right) / 2} y={HEIGHT - 6} textAnchor="middle" className="fill-subtle text-[11px]">
          compression ratio (log scale) →
        </text>
        <text transform={`translate(13 ${PAD.top + (HEIGHT - PAD.top - PAD.bottom) / 2}) rotate(-90)`} textAnchor="middle" className="fill-subtle text-[11px]">
          relative error (lower is better)
        </text>

        {ORDER.map((kind) => {
          const line = data.filter((p) => p.series === kind);
          if (line.length === 0) return null;
          const last = line[line.length - 1]!;
          const path = line.map((p, i) => `${i ? 'L' : 'M'}${scale.x(p.ratio)},${scale.y(p.error)}`).join(' ');
          return (
            <g key={kind}>
              <path d={path} fill="none" stroke={series[kind].color} strokeWidth={2} strokeLinejoin="round" />
              <text x={scale.x(last.ratio) + 10} y={scale.y(last.error)} dy="0.32em" className="fill-fg text-[12px] font-medium">
                {series[kind].name.split(' ')[0]}
              </text>
            </g>
          );
        })}

        {data.map((p) => (
          <g
            key={p.label}
            tabIndex={0}
            role="button"
            aria-label={describe(p)}
            onMouseEnter={() => setActive(p)}
            onFocus={() => setActive(p)}
            onBlur={() => setActive(null)}
            className="cursor-default outline-none"
            style={{ fill: series[p.series].color, stroke: 'var(--surface)', strokeWidth: 2 }}
          >
            <circle cx={scale.x(p.ratio)} cy={scale.y(p.error)} r={14} fill="transparent" stroke="none" />
            <Marker kind={p.series} x={scale.x(p.ratio)} y={scale.y(p.error)} size={active === p ? 6.5 : 5} />
          </g>
        ))}
      </svg>

      {active && (
        <div
          className="pointer-events-none absolute z-10 w-52 -translate-x-1/2 rounded-xl bg-raised px-3 py-2 text-xs shadow-lg ring-1 ring-line"
          style={{
            left: `${(scale.x(active.ratio) / WIDTH) * 100}%`,
            top: `calc(${(scale.y(active.error) / HEIGHT) * 100}% + 14px)`,
          }}
        >
          <p className="flex items-center gap-1.5 font-medium text-fg">
            <MarkerSwatch kind={active.series} />
            {active.label.includes('=') ? `JoLT at ${active.label.split('=')[1]} memory` : active.label}
          </p>
          <dl className="mt-1.5 grid grid-cols-2 gap-x-3 gap-y-0.5 text-muted">
            <dt>ratio</dt>
            <dd className="text-right font-mono text-fg">{active.ratio.toFixed(2)}x</dd>
            <dt>error</dt>
            <dd className="text-right font-mono text-fg">{active.error.toFixed(3)}</dd>
            <dt>keys / values</dt>
            <dd className="text-right font-mono text-fg">
              {active.keyError.toFixed(3)} / {active.valueError.toFixed(3)}
            </dd>
          </dl>
        </div>
      )}
      <figcaption className="sr-only">{caption}</figcaption>
    </figure>
  );
}
