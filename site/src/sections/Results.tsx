import { useId, useState } from 'react';
import { ErrorChart, MarkerSwatch } from '../components/ErrorChart';
import {
  matchedPairs,
  models,
  perplexity,
  points,
  provenance,
  series,
  type ModelId,
  type SeriesKey,
} from '../lib/results';

const SERIES: SeriesKey[] = ['jolt', 'int', 'low'];

function ModelSwitch({ value, onChange }: { value: ModelId; onChange: (id: ModelId) => void }) {
  return (
    <div role="radiogroup" aria-label="Model" className="inline-flex rounded-full bg-raised p-1 ring-1 ring-line">
      {models.map((m) => (
        <button
          key={m.id}
          type="button"
          role="radio"
          aria-checked={value === m.id}
          onClick={() => onChange(m.id)}
          className={`rounded-full px-4 py-1.5 text-sm font-medium transition-colors ${
            value === m.id ? 'bg-surface text-fg shadow-sm ring-1 ring-line' : 'text-muted hover:text-fg'
          }`}
        >
          {m.name}
        </button>
      ))}
    </div>
  );
}

function EqualMemory({ model, layer }: { model: ModelId; layer: string }) {
  return (
    <ul className="divide-y divide-line">
      {matchedPairs(model, layer).map(({ quantiser, baseline, jolt }) => {
        const change = (jolt.error - baseline.error) / baseline.error;
        return (
          <li key={quantiser} className="py-4 first:pt-0 last:pb-0">
            <p className="flex items-baseline justify-between text-sm">
              <span className="font-medium text-fg">
                {baseline.ratio.toFixed(2)}x <span className="text-muted">smaller</span>
              </span>
              <span className={`font-mono text-xs ${change < -0.005 ? 'text-good' : 'text-muted'}`}>
                {change < -0.005 ? `${Math.round(-change * 100)}% lower error` : 'tie'}
              </span>
            </p>
            <dl className="mt-2 grid grid-cols-[auto_1fr_auto] items-center gap-x-3 gap-y-1.5 text-xs">
              <dt className="flex items-center gap-1.5 text-muted">
                <MarkerSwatch kind="int" /> {quantiser}
              </dt>
              <dd className="h-1.5 rounded-full bg-raised">
                <div className="h-full rounded-full" style={{ width: `${Math.min(100, baseline.error * 200)}%`, background: series.int.color }} />
              </dd>
              <dd className="text-right font-mono text-fg">{baseline.error.toFixed(3)}</dd>
              <dt className="flex items-center gap-1.5 text-muted">
                <MarkerSwatch kind="jolt" /> JoLT
              </dt>
              <dd className="h-1.5 rounded-full bg-raised">
                <div className="h-full rounded-full" style={{ width: `${Math.min(100, jolt.error * 200)}%`, background: series.jolt.color }} />
              </dd>
              <dd className="text-right font-mono text-fg">{jolt.error.toFixed(3)}</dd>
            </dl>
          </li>
        );
      })}
    </ul>
  );
}

function Perplexity() {
  const names: Record<string, string> = { gpt2: 'GPT-2 small', tinyllama: 'TinyLlama 1.1B' };
  const tables = perplexity.models.map((m) => ({ model: m, ...perplexity.table(m) }));
  const ratios = tables[0]?.pairs.map((p) => p.quantiser.method) ?? [];
  return (
    <div className="surface p-5 sm:p-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h3 className="text-lg font-semibold tracking-tight">Perplexity at equal memory</h3>
        <p className="text-xs text-subtle">
          WikiText-2, {perplexity.parameters.chunks} × {perplexity.parameters.sequence_length} tokens, float32 cache
        </p>
      </div>
      <div className="mt-4 overflow-x-auto">
        <table className="data-table min-w-[30rem]">
          <caption className="sr-only">WikiText-2 perplexity, lower is better, each pair at equal memory</caption>
          <thead>
            <tr>
              <th scope="col">Memory</th>
              <th scope="col">Method</th>
              {tables.map((t) => (
                <th key={t.model} scope="col" className="num">
                  {names[t.model] ?? t.model}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              <td className="text-muted">1x</td>
              <td>uncompressed</td>
              {tables.map((t) => (
                <td key={t.model} className="num">{t.baseline?.perplexity.toFixed(2)}</td>
              ))}
            </tr>
            {ratios.map((quantiser) =>
              (['quantiser', 'jolt'] as const).map((side) => (
                <tr key={`${quantiser}-${side}`}>
                  {side === 'quantiser' && (
                    <td rowSpan={2} className="text-muted">
                      {(tables[0]!.pairs.find((p) => p.quantiser.method === quantiser)!.quantiser.ratio_achieved).toFixed(1)}x
                    </td>
                  )}
                  <td className="whitespace-nowrap">
                    <span className="inline-flex items-center gap-1.5">
                      <MarkerSwatch kind={side === 'jolt' ? 'jolt' : 'int'} />
                      {side === 'jolt' ? 'JoLT' : quantiser}
                    </span>
                  </td>
                  {tables.map((t) => {
                    const pair = t.pairs.find((p) => p.quantiser.method === quantiser);
                    if (!pair) return <td key={t.model} className="num">-</td>;
                    const mine = side === 'jolt' ? pair.jolt.perplexity : pair.quantiser.perplexity;
                    const other = side === 'jolt' ? pair.quantiser.perplexity : pair.jolt.perplexity;
                    const best = mine < other;
                    return (
                      <td key={t.model} className={`num ${best ? 'font-semibold text-fg' : 'text-muted'}`}>
                        {mine >= 1000 ? Math.round(mine).toLocaleString('en') : mine.toFixed(2)}
                        {best && <span className="sr-only"> (lower)</span>}
                      </td>
                    );
                  })}
                </tr>
              )),
            )}
          </tbody>
        </table>
      </div>
      <p className="mt-4 text-sm leading-6 text-muted">
        <strong className="font-medium text-fg">Lower reconstruction error is not lower perplexity.</strong>{' '}
        At equal memory JoLT ties int8, loses to int4 on both models and beats int2 only on GPT-2.
        When a quantiser exists at your ratio, prefer it; JoLT is for the ratios in between.
      </p>
    </div>
  );
}

export function Results() {
  const [model, setModel] = useState<ModelId>('gpt2');
  const [layer, setLayer] = useState('mean');
  const [table, setTable] = useState(false);
  const selectId = useId();
  const current = models.find((m) => m.id === model)!;
  const data = points(model, layer);
  const caption = `Relative reconstruction error against compression ratio for JoLT, integer quantisation and low-rank SVD on ${current.name}, ${
    layer === 'mean' ? `mean of layers ${current.layers.join(', ')}` : `layer ${layer}`
  }.`;

  return (
    <section id="results" className="section">
      <div className="container-x">
        <p className="eyebrow">Results</p>
        <h2 className="section-title">Same memory, lower reconstruction error.</h2>
        <p className="section-lede">
          K/V captured from two real models. Every comparison gives JoLT exactly the memory the
          quantiser uses, because quantisers never land on round ratios (int4 is 3.99x).
        </p>

        <div className="mt-10 flex flex-wrap items-center gap-3">
          <ModelSwitch
            value={model}
            onChange={(id) => {
              setModel(id);
              setLayer('mean');
            }}
          />
          <label htmlFor={selectId} className="sr-only">Layer</label>
          <select
            id={selectId}
            value={layer}
            onChange={(e) => setLayer(e.target.value)}
            className="rounded-full bg-raised px-4 py-2 text-sm text-fg ring-1 ring-line"
          >
            <option value="mean">Mean of layers {current.layers.join(', ')}</option>
            {current.layers.map((l) => (
              <option key={l} value={l}>Layer {l}</option>
            ))}
          </select>
          <span className="text-xs text-subtle">{current.detail}</span>
        </div>

        <div className="mt-6 grid gap-4 lg:grid-cols-[1.7fr_1fr]">
          <div className="surface p-4 sm:p-6">
            <ul className="flex flex-wrap gap-x-5 gap-y-2 text-xs text-muted" aria-label="Legend">
              {SERIES.map((k) => (
                <li key={k} className="flex items-center gap-1.5">
                  <MarkerSwatch kind={k} />
                  <span className="font-medium text-fg">{series[k].name}</span>
                  <span className="hidden sm:inline">{series[k].detail}</span>
                </li>
              ))}
            </ul>
            <div className="mt-4">
              {table ? (
                <div className="overflow-x-auto">
                  <table className="data-table min-w-[28rem]">
                    <caption className="sr-only">{caption}</caption>
                    <thead>
                      <tr>
                        <th scope="col">Contender</th>
                        <th scope="col" className="num">Ratio</th>
                        <th scope="col" className="num">Keys</th>
                        <th scope="col" className="num">Values</th>
                        <th scope="col" className="num">Combined</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.map((p) => (
                        <tr key={p.label}>
                          <td>
                            <span className="inline-flex items-center gap-1.5">
                              <MarkerSwatch kind={p.series} />
                              <code className="text-xs">{p.label}</code>
                            </span>
                          </td>
                          <td className="num">{p.ratio.toFixed(2)}x</td>
                          <td className="num">{p.keyError.toFixed(3)}</td>
                          <td className="num">{p.valueError.toFixed(3)}</td>
                          <td className="num">{p.error.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <ErrorChart data={data.filter((p) => !p.label.startsWith('jolt@'))} caption={caption} />
              )}
            </div>
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-subtle">
              <span>
                Combined error √((e<sub>K</sub>² + e<sub>V</sub>²) / 2). The chart plots JoLT at each
                quantiser’s memory; the table adds its round-ratio runs.
              </span>
              <button
                type="button"
                onClick={() => setTable((t) => !t)}
                aria-pressed={table}
                className="rounded-full px-3 py-1 text-muted ring-1 ring-line hover:bg-raised hover:text-fg"
              >
                {table ? 'Show chart' : 'Show as table'}
              </button>
            </div>
          </div>

          <div className="surface p-5 sm:p-6">
            <h3 className="text-lg font-semibold tracking-tight">At equal memory</h3>
            <p className="mt-1 text-sm text-muted">Each quantiser against JoLT at its exact byte count.</p>
            <div className="mt-5">
              <EqualMemory model={model} layer={layer} />
            </div>
          </div>
        </div>

        <div className="mt-4">
          <Perplexity />
        </div>

        <p className="mt-6 text-xs leading-5 text-subtle">
          Measured on a {provenance.device} at commit <code>{provenance.commit}</code>, read from{' '}
          <a className="underline underline-offset-2 hover:text-fg" href="https://github.com/sachncs/kvcompress/tree/master/results">
            results/*.json
          </a>
          . Reproduce with <code>kvfold benchmark --suite reconstruction --kv tests/fixtures/kv/gpt2.safetensors</code>.
          Your model will differ: capture its K/V and measure.
        </p>
      </div>
    </section>
  );
}
