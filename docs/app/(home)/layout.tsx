import { HomeLayout } from 'fumadocs-ui/layouts/home';
import { baseOptions } from '@/lib/layout.shared';

export default function Layout({ children }: LayoutProps<'/'>) {
  return (
    <HomeLayout
      {...baseOptions()}
      links={[
        { text: 'Docs', url: '/docs/core' },
        { text: 'ochreml.nn', url: '/docs/nn' },
        { text: 'CLI', url: '/docs/cli' },
        { text: 'MCP', url: '/docs/mcp' },
      ]}
    >
      {children}
    </HomeLayout>
  );
}
