import { useState } from 'react';

/** A labelled code block with a copy-to-clipboard button. */
export function CodePanel({ code, label }: { code: string; label: string }) {
  const [copied, setCopied] = useState(false);

  async function copy() {
    await navigator.clipboard.writeText(code);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  }

  return (
    <div className="code-panel">
      <div className="code-panel-head">
        <span>{label}</span>
        <button
          type="button"
          onClick={copy}
          className="rounded-md px-2 py-1 font-sans text-xs text-muted ring-1 ring-line transition-colors hover:bg-raised hover:text-fg"
        >
          {copied ? 'Copied' : 'Copy'}
          <span className="sr-only" aria-live="polite">
            {copied ? ' code copied to clipboard' : ''}
          </span>
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  );
}
