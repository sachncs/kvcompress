import { Logo } from '../components/Logo';
import { footerLinks, site } from '../lib/content';

export function Footer() {
  return (
    <footer className="relative border-t border-line pb-10 pt-16">
      <div className="container-x">
        <div className="grid grid-cols-2 gap-10 sm:grid-cols-3 lg:grid-cols-5">
          <div className="col-span-2">
            <Logo />
            <p className="mt-4 max-w-xs text-sm leading-6 text-muted">{site.tagline}</p>
          </div>
          <FooterColumn title="Product" links={footerLinks.product} />
          <FooterColumn title="Resources" links={footerLinks.resources} />
          <FooterColumn title="Community" links={footerLinks.community} />
        </div>

        <div className="mt-14 h-px bg-line" />
        <div className="mt-6 flex flex-col items-start justify-between gap-3 sm:flex-row sm:items-center">
          <p className="text-xs text-subtle">
            © {new Date().getFullYear()} {site.author}. Released under {site.license}.
          </p>
          <p className="text-xs text-subtle">
            Numbers on this site are read from the repository&rsquo;s results/*.json.
          </p>
        </div>
      </div>
    </footer>
  );
}

function FooterColumn({
  title,
  links,
}: {
  title: string;
  links: readonly { label: string; href: string }[];
}) {
  return (
    <div>
      <h3 className="text-xs font-semibold uppercase tracking-widest text-subtle">
        {title}
      </h3>
      <ul className="mt-4 space-y-2.5">
        {links.map((l) => (
          <li key={l.label}>
            <a
              href={l.href}
              className="text-sm text-muted transition-colors duration-200 hover:text-fg"
            >
              {l.label}
            </a>
          </li>
        ))}
      </ul>
    </div>
  );
}