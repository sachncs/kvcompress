import { methods } from '../lib/content';
import { speed } from '../lib/results';

function milliseconds(value: number): string {
  return value >= 10 ? `${Math.round(value)} ms` : `${value.toFixed(1)} ms`;
}

export function Methods() {
  return (
    <section id="methods" className="section border-t border-line">
      <div className="container-x">
        <p className="eyebrow">Methods</p>
        <h2 className="section-title">One interface, every trade-off.</h2>
        <p className="section-lede">
          Pick a method by name; <code className="text-fg">Compression.enable(model, "int4")</code> and{' '}
          <code className="text-fg">Compressor.create("jolt", ratio=3.0)</code> take the same names.
        </p>

        <div className="mt-10 overflow-x-auto rounded-2xl bg-surface ring-1 ring-line">
          <table className="data-table min-w-[46rem]">
            <caption className="sr-only">
              Compression methods, their rate, when to use them, and measured compress time per layer
            </caption>
            <thead>
              <tr>
                <th scope="col" className="pl-5 pt-4">Method</th>
                <th scope="col" className="pt-4">Ratio</th>
                <th scope="col" className="pt-4">What it does</th>
                <th scope="col" className="pt-4">Use it for</th>
                <th scope="col" className="num pt-4 pr-5">Compress / restore</th>
              </tr>
            </thead>
            <tbody>
              {methods.map((m) => {
                const timing = m.speedLabel ? speed(m.speedLabel) : null;
                return (
                  <tr key={m.name}>
                    <td className="pl-5">
                      <span className="font-medium text-fg">{m.label}</span>
                      <code className="mt-0.5 block text-xs text-subtle">{m.name}</code>
                    </td>
                    <td className="whitespace-nowrap font-mono text-xs text-muted">{m.rate}</td>
                    <td className="max-w-xs text-muted">{m.summary}</td>
                    <td className="max-w-[14rem] text-muted">{m.when}</td>
                    <td className="num whitespace-nowrap pr-5 text-xs text-muted">
                      {timing ? `${milliseconds(timing.compress)} / ${milliseconds(timing.restore)}` : '-'}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-subtle">
          Times are means per GPT-2 layer (K and V, 12 × 256 × 64, float16) on a laptop CPU, from
          results/speed.json; treat them as upper bounds.
        </p>
      </div>
    </section>
  );
}
