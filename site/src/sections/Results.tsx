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

function SinkSwitch({ value, onChange }: { value: boolean; onChange: (sinks: boolean) => void }) {
  const options = [
    { sinks: true, label: 'Sinks stored exactly' },
    { sinks: false, label: 'Paper setting' },
  ];
  return (
    <div role="radiogroup" aria-label="Sink tokens" className="inline-flex rounded-full bg-raised p-1 ring-1 ring-line">
      {options.map((o) => (
        <button
          key={o.label}
          type="button"
          role="radio"
          aria-checked={value === o.sinks}
          onClick={() => onChange(o.sinks)}
          className={`rounded-full px-3 py-1 text-xs font-medium transition-colors ${
            value === o.sinks ? 'bg-surface text-fg shadow-sm ring-1 ring-line' : 'text-muted hover:text-fg'
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

function sinkSummary(): string {
  const int2 = perplexity.sinkEffect('tinyllama', 'int2');
  const int4 = perplexity.sinkEffect('tinyllama', 'int4');
  if (!int2 || !int4) return '';
  return `On TinyLlama, int4 goes from ${int4.without.perplexity.toFixed(2)} to ${int4.with.perplexity.toFixed(2)} and int2 from ${Math.round(int2.without.perplexity)} to ${int2.with.perplexity.toFixed(2)}.`;
}

const PERPLEXITY_NOTE = {
  sinks: `kvfold's default, beyond the paper: the few tokens per layer whose values are tiny but take most of the attention are stored exactly, and the rest is compressed. ${sinkSummary()} The ratios include the sink bytes. JoLT ties int8 but still trails int4 and int2 at their own memory: lower reconstruction error is not lower perplexity.`,
  paper: 'Sink tokens compressed like every other token, as in the paper. Low-bit codes destroy them, and with them the model: compare the sinks setting.',
};

function formatPerplexity(value: number): string {
  return value >= 1000 ? Math.round(value).toLocaleString('en') : value.toFixed(2);
}

function Perplexity() {
  const [sinks, setSinks] = useState(true);
  const names: Record<string, string> = { gpt2: 'GPT-2 small', tinyllama: 'TinyLlama 1.1B' };
  const tables = perplexity.models.map((m) => ({ model: m, ...perplexity.table(m, sinks) }));
  const quantisers = tables[0]?.pairs.map((p) => p.quantiser.method) ?? [];
  return (
    <div className="surface p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-lg font-semibold tracking-tight">Perplexity at equal memory</h3>
          <p className="mt-1 text-xs text-subtle">
            WikiText-2, {perplexity.parameters.chunks} × {perplexity.parameters.sequence_length} tokens, float32
            cache; JoLT gets each quantiser&rsquo;s exact bytes
          </p>
        </div>
        <SinkSwitch value={sinks} onChange={setSinks} />
      </div>
      <div className="mt-4 overflow-x-auto">
        <table className="data-table min-w-[30rem]">
          <caption className="sr-only">
            WikiText-2 perplexity, lower is better, each pair at equal memory,{' '}
            {sinks ? 'with attention-sink tokens stored exactly' : 'with sink tokens compressed'}
          </caption>
          <thead>
            <tr>
              <th scope="col">Pair</th>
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
            {quantisers.map((quantiser) =>
              (['quantiser', 'jolt'] as const).map((side) => (
                <tr key={`${quantiser}-${side}`}>
                  {side === 'quantiser' && (
                    <td rowSpan={2} className="text-muted">
                      {quantiser}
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
                    const row = side === 'jolt' ? pair.jolt : pair.quantiser;
                    const other = side === 'jolt' ? pair.quantiser : pair.jolt;
                    const best = Number(formatPerplexity(row.perplexity).replace(/,/g, '')) < Number(formatPerplexity(other.perplexity).replace(/,/g, ''));
                    return (
                      <td key={t.model} className={`num ${best ? 'font-semibold text-fg' : 'text-muted'}`}>
                        {formatPerplexity(row.perplexity)}
                        {best && <span className="sr-only"> (lower)</span>}
                        <span className="ml-2 text-[11px] font-normal text-subtle">{row.ratio_achieved.toFixed(2)}x</span>
                      </td>
                    );
                  })}
                </tr>
              )),
            )}
          </tbody>
        </table>
      </div>
      <p className="mt-4 text-sm leading-6 text-muted">{PERPLEXITY_NOTE[sinks ? 'sinks' : 'paper']}</p>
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
