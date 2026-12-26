import { CodePanel } from '../components/CodePanel';
import { steps } from '../lib/content';

export function Quickstart() {
  return (
    <section id="quickstart" className="section border-t border-line">
      <div className="container-x">
        <p className="eyebrow">Quickstart</p>
        <h2 className="section-title">From install to a measured choice.</h2>
        <ol className="mt-12 space-y-12">
          {steps.map((step, i) => (
            <li key={step.title} className="grid gap-6 lg:grid-cols-[1fr_1.6fr]">
              <div className="flex gap-4">
                <span
                  aria-hidden
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-raised font-mono text-sm text-fg ring-1 ring-line"
                >
                  {i + 1}
                </span>
                <div>
                  <h3 className="text-lg font-semibold tracking-tight">{step.title}</h3>
                  <p className="mt-1.5 text-sm leading-6 text-muted">{step.body}</p>
                </div>
              </div>
              <CodePanel code={step.code} label={step.language} />
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
