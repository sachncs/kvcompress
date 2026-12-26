import { status } from '../lib/content';

export function Status() {
  return (
    <section id="status" className="section border-t border-line">
      <div className="container-x">
        <p className="eyebrow">Status</p>
        <h2 className="section-title">What is verified, and what is not yet.</h2>
        <ul className="mt-10 grid gap-3 md:grid-cols-2">
          {status.map((item) => (
            <li key={item.name} className="surface p-5">
              <p className="flex items-center justify-between gap-3">
                <span className="font-medium text-fg">{item.name}</span>
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-medium ring-1 ring-line ${
                    item.state === 'verified' ? 'text-good' : 'text-warn'
                  }`}
                >
                  <span aria-hidden>{item.state === 'verified' ? '✓' : '…'}</span>
                  {item.state === 'verified' ? 'Verified' : 'Pending'}
                </span>
              </p>
              <p className="mt-2 text-sm leading-6 text-muted">{item.body}</p>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
