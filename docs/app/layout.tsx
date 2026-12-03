import type { Metadata } from 'next';
import { RootProvider } from 'fumadocs-ui/provider/next';
import './global.css';
import { Inter } from 'next/font/google';

const inter = Inter({
  subsets: ['latin'],
});

const SITE_URL = 'https://ochreml.takataka.tech';

export const metadata: Metadata = {
  metadataBase: new URL(SITE_URL),
  title: {
    default: 'OchreML — Fast Rust Machine Learning & Deep Learning for Python',
    template: '%s | OchreML',
  },
  description:
    'Drop-in Scikit-Learn & PyTorch alternative written in Rust. 63 Classical ML estimators, ochreml.nn deep learning, zero-Python CLI, and MCP server in one 21.8 MB zero-dependency wheel.',
  keywords: [
    'OchreML',
    'Rust machine learning',
    'PyO3 machine learning',
    'fast scikit-learn alternative',
    'lightweight PyTorch alternative',
    'CUDA machine learning Python',
    'wgpu machine learning',
    'Google TPU PJRT Python',
    'MCP machine learning server',
    'zero dependency ML CLI',
  ],
  authors: [{ name: 'OchreML Contributors', url: 'https://github.com/arufadesuwa/ochreml' }],
  creator: 'arufadesuwa',
  alternates: {
    canonical: '/',
  },
  openGraph: {
    type: 'website',
    url: SITE_URL,
    siteName: 'OchreML',
    title: 'OchreML — Heavyweight ML, Without the Weight',
    description:
      '63 Classical ML estimators (100% CPU win rate vs scikit-learn), Rust autograd in ochreml.nn, zero-Python CLI, and pure-stdlib MCP server in one 21.8 MB wheel.',
    locale: 'en_US',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'OchreML — Heavyweight ML, Without the Weight',
    description:
      'Fast Rust ML & Deep Learning for Python: 0.61 ms cold import, 63 estimators, ochreml.nn, CLI & MCP server in one 21.8 MB wheel.',
  },
  robots: {
    index: true,
    follow: true,
    googleBot: {
      index: true,
      follow: true,
      'max-image-preview': 'large',
      'max-snippet': -1,
    },
  },
};

const SOFTWARE_JSON_LD = {
  '@context': 'https://schema.org',
  '@type': 'SoftwareApplication',
  name: 'OchreML',
  applicationCategory: 'DeveloperApplication',
  operatingSystem: 'Linux, macOS, Windows',
  softwareVersion: '0.3.7',
  url: SITE_URL,
  codeRepository: 'https://github.com/arufadesuwa/ochreml',
  license: 'https://opensource.org/licenses/MIT',
  programmingLanguage: ['Rust', 'Python'],
  description:
    'Classical machine learning (63 Scikit-Learn compatible estimators), Rust autograd deep learning (ochreml.nn), zero-Python CLI, and pure-stdlib MCP server compiled into a 21.8 MB zero-dependency wheel.',
  offers: {
    '@type': 'Offer',
    price: '0',
    priceCurrency: 'USD',
  },
};

export default function Layout({ children }: LayoutProps<'/'>) {
  return (
    <html lang="en" className={inter.className} suppressHydrationWarning>
      <body className="flex flex-col min-h-screen">
        <script
          type="application/ld+json"
          dangerouslySetInnerHTML={{ __html: JSON.stringify(SOFTWARE_JSON_LD) }}
        />
        <RootProvider>{children}</RootProvider>
      </body>
    </html>
  );
}
