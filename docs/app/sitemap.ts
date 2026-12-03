import type { MetadataRoute } from 'next';
import { source } from '@/lib/source';

const SITE_URL = 'https://ochreml.takataka.tech';

export default function sitemap(): MetadataRoute.Sitemap {
  const now = new Date();

  const staticRoutes: MetadataRoute.Sitemap = [
    {
      url: SITE_URL,
      lastModified: now,
      changeFrequency: 'weekly',
      priority: 1.0,
    },
    {
      url: `${SITE_URL}/llms.txt`,
      lastModified: now,
      changeFrequency: 'weekly',
      priority: 0.7,
    },
  ];

  const docRoutes: MetadataRoute.Sitemap = source.getPages().map((page) => ({
    url: `${SITE_URL}${page.url}`,
    lastModified: now,
    changeFrequency: 'weekly',
    priority: page.slugs.length <= 1 ? 0.9 : 0.75,
  }));

  return [...staticRoutes, ...docRoutes];
}
