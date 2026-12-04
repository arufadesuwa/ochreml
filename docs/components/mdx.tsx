import defaultMdxComponents from 'fumadocs-ui/mdx';
import type { MDXComponents } from 'mdx/types';
import { PythonOnly, RustOnly } from '@/components/docs-language';

export function getMDXComponents(components?: MDXComponents) {
  return {
    ...defaultMdxComponents,
    PythonOnly,
    RustOnly,
    ...components,
  } satisfies MDXComponents;
}

export const useMDXComponents = getMDXComponents;

declare global {
  type MDXProvidedComponents = ReturnType<typeof getMDXComponents>;
}
