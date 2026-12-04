'use client';

import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';

export type DocsLang = 'python' | 'rust';

const STORAGE_KEY = 'ochreml-docs-lang';

interface DocsLanguageContextValue {
  lang: DocsLang;
  setLang: (next: DocsLang) => void;
}

const DocsLanguageContext = createContext<DocsLanguageContextValue>({
  lang: 'python',
  setLang: () => {},
});

export function useDocsLanguage(): DocsLanguageContextValue {
  return useContext(DocsLanguageContext);
}

export function DocsLanguageProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<DocsLang>('python');

  useEffect(() => {
    try {
      const saved = window.localStorage.getItem(STORAGE_KEY);
      if (saved === 'python' || saved === 'rust') {
        setLangState(saved);
      }
    } catch {
      // Ignore storage access errors
    }

    const onStorage = (e: StorageEvent) => {
      if (e.key === STORAGE_KEY && (e.newValue === 'python' || e.newValue === 'rust')) {
        setLangState(e.newValue);
      }
    };
    window.addEventListener('storage', onStorage);
    return () => window.removeEventListener('storage', onStorage);
  }, []);

  const setLang = (next: DocsLang) => {
    setLangState(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      // Ignore storage write errors
    }
  };

  return (
    <DocsLanguageContext.Provider value={{ lang, setLang }}>
      {children}
    </DocsLanguageContext.Provider>
  );
}

export function DocsLanguageSwitcher() {
  const { lang, setLang } = useDocsLanguage();

  return (
    <div
      role="radiogroup"
      aria-label="Documentation language"
      className="grid grid-cols-2 gap-0.5 rounded-lg border border-fd-border bg-fd-secondary/50 p-0.5 text-xs"
    >
      <button
        type="button"
        role="radio"
        aria-checked={lang === 'python'}
        onClick={() => setLang('python')}
        className={`cursor-pointer rounded-md px-2.5 py-1.5 text-center font-medium transition-colors ${
          lang === 'python'
            ? 'bg-fd-background text-fd-foreground shadow-xs'
            : 'text-fd-muted-foreground hover:text-fd-foreground'
        }`}
      >
        Python
      </button>
      <button
        type="button"
        role="radio"
        aria-checked={lang === 'rust'}
        onClick={() => setLang('rust')}
        className={`cursor-pointer rounded-md px-2.5 py-1.5 text-center font-medium transition-colors ${
          lang === 'rust'
            ? 'bg-fd-background text-fd-foreground shadow-xs'
            : 'text-fd-muted-foreground hover:text-fd-foreground'
        }`}
      >
        Rust
      </button>
    </div>
  );
}

export function PythonOnly({ children }: { children: ReactNode }) {
  const { lang } = useDocsLanguage();
  if (lang !== 'python') return null;
  return <>{children}</>;
}

export function RustOnly({ children }: { children: ReactNode }) {
  const { lang } = useDocsLanguage();
  if (lang !== 'rust') return null;
  return <>{children}</>;
}
