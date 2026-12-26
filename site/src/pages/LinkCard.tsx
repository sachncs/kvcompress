export function LinkCard({ number, title, body }: { number: string; title: string; body: string }) {
  return <div className="surface p-4"><span className="font-mono text-xs text-brand-fg">{number}</span><h3 className="mt-3 text-sm font-semibold">{title}</h3><p className="mt-1 text-xs leading-5 text-muted">{body}</p></div>;
}
