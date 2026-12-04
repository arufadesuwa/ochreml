'use client';

import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import { DocsLayout as DesktopDocsLayout } from 'fumadocs-ui/layouts/docs';
import { DocsLayout as FluxDocsLayout } from 'fumadocs-ui/layouts/flux';
import type * as PageTree from 'fumadocs-core/page-tree';
import { DocsLanguageProvider, DocsLanguageSwitcher } from '@/components/docs-language';

const MOBILE_MEDIA_QUERY = '(max-width: 1023px)';

const ResponsiveLayoutContext = createContext(false);

export function useIsMobileLayout(): boolean {
  return useContext(ResponsiveLayoutContext);
}

export interface ResponsiveDocsLayoutProps {
  tree: PageTree.Root;
  navTitle: string;
  githubUrl: string;
  children: ReactNode;
}

export function ResponsiveDocsLayout({
  tree,
  navTitle,
  githubUrl,
  children,
}: ResponsiveDocsLayoutProps) {
  // Default to desktop during SSR and initial hydration to avoid mismatches.
  const [isMobile, setIsMobile] = useState(false);

  useEffect(() => {
    const mediaQuery = window.matchMedia(MOBILE_MEDIA_QUERY);
    setIsMobile(mediaQuery.matches);

    const handleChange = (event: MediaQueryListEvent) => {
      setIsMobile(event.matches);
    };

    mediaQuery.addEventListener('change', handleChange);
    return () => mediaQuery.removeEventListener('change', handleChange);
  }, []);

  const nav = { title: navTitle };
  const sidebar = { banner: <DocsLanguageSwitcher /> };

  return (
    <DocsLanguageProvider>
      <ResponsiveLayoutContext.Provider value={isMobile}>
        {isMobile ? (
          <FluxDocsLayout tree={tree} nav={nav} sidebar={sidebar} githubUrl={githubUrl}>
            {children}
          </FluxDocsLayout>
        ) : (
          <DesktopDocsLayout tree={tree} nav={nav} sidebar={sidebar} githubUrl={githubUrl}>
            {children}
          </DesktopDocsLayout>
        )}
      </ResponsiveLayoutContext.Provider>
    </DocsLanguageProvider>
  );
}
