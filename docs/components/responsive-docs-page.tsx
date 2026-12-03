'use client';

import type { ReactNode } from 'react';
import type { TOCItemType } from 'fumadocs-core/toc';
import {
  DocsBody as DesktopDocsBody,
  DocsDescription as DesktopDocsDescription,
  DocsPage as DesktopDocsPage,
  DocsTitle as DesktopDocsTitle,
  MarkdownCopyButton,
  ViewOptionsPopover,
} from 'fumadocs-ui/layouts/docs/page';
import {
  DocsBody as FluxDocsBody,
  DocsDescription as FluxDocsDescription,
  DocsPage as FluxDocsPage,
  DocsTitle as FluxDocsTitle,
} from 'fumadocs-ui/layouts/flux/page';
import { useIsMobileLayout } from './responsive-docs-layout';

export interface ResponsiveDocsPageProps {
  toc?: TOCItemType[];
  full?: boolean;
  title: string;
  description?: string;
  markdownUrl: string;
  githubUrl: string;
  children: ReactNode;
}

export function ResponsiveDocsPage({
  toc,
  full,
  title,
  description,
  markdownUrl,
  githubUrl,
  children,
}: ResponsiveDocsPageProps) {
  const isMobile = useIsMobileLayout();

  const actions = (
    <div className="flex flex-row gap-2 items-center border-b pb-6">
      <MarkdownCopyButton markdownUrl={markdownUrl} />
      <ViewOptionsPopover markdownUrl={markdownUrl} githubUrl={githubUrl} />
    </div>
  );

  if (isMobile) {
    return (
      <FluxDocsPage toc={toc} full={full}>
        <FluxDocsTitle>{title}</FluxDocsTitle>
        <FluxDocsDescription className="mb-0">{description}</FluxDocsDescription>
        {actions}
        <FluxDocsBody>{children}</FluxDocsBody>
      </FluxDocsPage>
    );
  }

  return (
    <DesktopDocsPage toc={toc} full={full}>
      <DesktopDocsTitle>{title}</DesktopDocsTitle>
      <DesktopDocsDescription className="mb-0">{description}</DesktopDocsDescription>
      {actions}
      <DesktopDocsBody>{children}</DesktopDocsBody>
    </DesktopDocsPage>
  );
}
