import { faqs, site } from '../lib/content';

export function FAQ() {
  return (
    <section id="faq" className="section border-t border-line">
      <div className="container-x grid gap-12 lg:grid-cols-[1fr_1.6fr]">
        <div>
          <p className="eyebrow">FAQ</p>
          <h2 className="section-title">Short answers.</h2>
          <p className="mt-4 text-sm leading-6 text-muted">
            Anything else:{' '}
            <a className="underline underline-offset-2 hover:text-fg" href={`${site.repo}/issues`}>
              open an issue
            </a>
            .
          </p>
        </div>
        <div className="divide-y divide-line border-y border-line">
          {faqs.map((f, i) => (
            <details key={f.q} className="group py-1" open={i === 0}>
              <summary className="flex cursor-pointer list-none items-center justify-between gap-6 py-4 text-left font-medium text-fg [&::-webkit-details-marker]:hidden">
                {f.q}
                <span aria-hidden className="text-subtle transition-transform group-open:rotate-45">+</span>
              </summary>
              <p className="pb-5 text-sm leading-7 text-muted">{f.a}</p>
            </details>
          ))}
        </div>
      </div>

      <div className="container-x mt-20">
        <div className="surface flex flex-col gap-6 p-6 sm:flex-row sm:items-center sm:justify-between sm:p-8">
          <div>
            <p className="eyebrow">Based on the paper</p>
            <h3 className="mt-2 max-w-2xl text-lg font-semibold tracking-tight text-balance">{site.paper.title}</h3>
            <p className="mt-2 text-sm text-muted">
              {site.paper.authors} · {site.paper.year} · arXiv:{site.paper.arxiv}. kvfold is an
              independent re-implementation; the algorithm and theory belong to the paper’s authors.
            </p>
          </div>
          <a href={site.paper.url} className="btn-secondary shrink-0">
            Read on arXiv <span aria-hidden>↗</span>
          </a>
        </div>
      </div>
    </section>
  );
}
