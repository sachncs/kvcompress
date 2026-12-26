import type { ReactNode } from 'react';
import { ThemeProvider } from './lib/theme';
import { Navbar } from './components/Navbar';
import { Footer } from './components/Footer';
import { Hero } from './sections/Hero';
import { Results } from './sections/Results';
import { Methods } from './sections/Methods';
import { Quickstart } from './sections/Quickstart';
import { Status } from './sections/Status';
import { FAQ } from './sections/FAQ';
import { DocsPage } from './pages/DocsPage';
import { OnboardingPage } from './pages/OnboardingPage';
import { ExamplesPage } from './pages/ExamplesPage';

const pages: Record<string, () => ReactNode> = {
  docs: () => <DocsPage />,
  onboarding: () => <OnboardingPage />,
  examples: () => <ExamplesPage />,
};

function Home() {
  return (
    <main id="main">
      <Hero />
      <Results />
      <Methods />
      <Quickstart />
      <Status />
      <FAQ />
    </main>
  );
}

export default function App() {
  const page = new URLSearchParams(window.location.search).get('page') ?? 'home';
  const render = pages[page] ?? (() => <Home />);
  return (
    <ThemeProvider>
      <div className="relative min-h-screen overflow-x-clip bg-canvas text-fg">
        <Navbar />
        {render()}
        <Footer />
      </div>
    </ThemeProvider>
  );
}
