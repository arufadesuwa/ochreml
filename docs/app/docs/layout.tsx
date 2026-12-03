import { source } from '@/lib/source';
import { appName, gitConfig } from '@/lib/shared';
import { ResponsiveDocsLayout } from '@/components/responsive-docs-layout';

export default function Layout({ children }: LayoutProps<'/docs'>) {
  return (
    <ResponsiveDocsLayout
      tree={source.getPageTree()}
      navTitle={appName}
      githubUrl={`https://github.com/${gitConfig.user}/${gitConfig.repo}`}
    >
      {children}
    </ResponsiveDocsLayout>
  );
}
