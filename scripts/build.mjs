import { build } from 'esbuild'
import { writeFile } from 'node:fs/promises'
import { readFileSync } from 'node:fs'

const { name } = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'))

await build({
  entryPoints: ['src/host/index.ts'],
  outfile: 'dist/host.js',
  bundle: true,
  platform: 'node',
  format: 'esm',
  target: 'node24',
  external: ['@deepseek-ai/*'],
})

const client = await build({
  entryPoints: ['src/client/index.tsx'],
  outfile: 'dist/client.js',
  bundle: true,
  write: false,
  format: 'cjs',
  platform: 'browser',
  target: 'es2022',
  external: ['react', 'react/jsx-runtime'],
  loader: { '.module.css': 'local-css' },
})

const body = client.outputFiles.find(file => file.path.endsWith('.js'))?.text
const css = client.outputFiles.find(file => file.path.endsWith('.css'))?.text
if (!body || !css) throw new Error('The DSH client build must emit JavaScript and CSS.')

await writeFile('dist/client.js', `window.__ModuleLoader__.load({
  id: ${JSON.stringify(name)},
  factory: (require) => {
    const module = { exports: {} };
    const exports = module.exports;
    Object.defineProperty(exports, Symbol.toStringTag, { value: 'Module' });
    const style = document.createElement('style');
    style.textContent = ${JSON.stringify(css)};
    const evaluate = () => {
${body}
      return module.exports;
    };
    const client = evaluate();
    return { ...client, apply(ctx) {
      ctx.effect(() => {
        document.head.append(style);
        return () => style.remove();
      });
      return client.apply(ctx);
    }};
  }
});\n`)
