import { CodePanel } from '../components/CodePanel';
import { heroCode, site } from '../lib/content';
import { matchedPairs } from '../lib/results';

function int2Advantage(): string {
  const pair = matchedPairs('gpt2', 'mean').find((p) => p.quantiser === 'int2');
  if (!pair) return '';
  return `${Math.round((1 - pair.jolt.error / pair.baseline.error) * 100)}%`;
}

export function Hero() {
  const facts = [
    { value: 'Any ratio', label: 'JoLT meets byte budgets no quantiser offers, such as 3x or 6x' },
    { value: int2Advantage(), label: 'lower reconstruction error than int2 at equal memory (GPT-2, 8x)' },
    { value: '0 weights', label: 'changed: kvfold wraps the cache hook and restores it on exit' },
  ];
  return (
    <section id="top" className="relative overflow-hidden pt-28 pb-16 sm:pt-36 sm:pb-24">
      <div aria-hidden className="pointer-events-none absolute inset-0 -z-10 grid-bg" />
      <div className="container-x">
        <div className="grid items-center gap-12 lg:grid-cols-[1.15fr_1fr]">
          <div>
            <span className="chip">
              <span className="h-1.5 w-1.5 rounded-full bg-good" aria-hidden />
              v{site.version} · pre-release · {site.license}
            </span>
            <h1 className="mt-6 text-4xl font-semibold tracking-[-0.04em] text-balance sm:text-5xl xl:text-[3.5rem] xl:leading-[1.05]">
              Shrink the KV cache. Know exactly what it costs.
            </h1>
            <p className="mt-6 max-w-xl text-lg leading-8 text-muted">
              kvfold compresses the key/value cache of decoder-only LLMs inside Hugging Face
              Transformers, with JoLT, integer and FP8 quantisation behind one interface, and
              publishes the error each one costs on real models.
            </p>
            <div className="mt-8 flex flex-wrap gap-3">
              <a href="#quickstart" className="btn-primary">
                Get started
                <span aria-hidden>→</span>
              </a>
              <a href="#results" className="btn-secondary">
                See the results
              </a>
            </div>
            <p className="mt-5 text-sm text-subtle">
              Python 3.11–3.13 · PyTorch ≥ 2.5 · independent implementation of{' '}
              <a href={site.paper.url} className="underline underline-offset-2 hover:text-fg">
                Krishnan &amp; Schulz (2026)
              </a>
            </p>
          </div>
          <CodePanel code={heroCode} label="generate.py" />
        </div>

        <dl className="mt-14 grid gap-px overflow-hidden rounded-2xl bg-line ring-1 ring-line sm:grid-cols-3">
          {facts.map((f) => (
            <div key={f.value} className="bg-surface px-5 py-5">
              <dt className="sr-only">{f.label}</dt>
              <dd>
                <span className="block text-2xl font-semibold tracking-tight text-fg">{f.value}</span>
                <span className="mt-1 block text-sm leading-6 text-muted">{f.label}</span>
              </dd>
            </div>
          ))}
        </dl>
      </div>
    </section>
  );
}
