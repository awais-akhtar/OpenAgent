import { createHash } from 'node:crypto';
import { existsSync, readFileSync, readdirSync, realpathSync, statSync } from 'node:fs';
import path from 'node:path';
import { build } from 'vite';

const root = process.cwd();
const output = path.resolve(root, 'dist');
const productionWebs = [path.resolve(root, '../web'), path.resolve(root, '../openagent/web')]
  .map(web => existsSync(web) ? realpathSync(web) : web);
const actualOutput = existsSync(output) ? realpathSync(output) : output;
if (productionWebs.some(web => actualOutput === web || actualOutput.startsWith(`${web}${path.sep}`) || web.startsWith(`${actualOutput}${path.sep}`))) {
  throw new Error(`Unsafe build output: ${output}`);
}
function digestTree(directory) {
  if (!existsSync(directory)) return 'absent';
  const records = [];
  const visit = (current) => {
    for (const entry of readdirSync(current, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      const full = path.join(current, entry.name);
      if (entry.isDirectory()) visit(full);
      else if (entry.isFile()) records.push(`${path.relative(directory, full)}:${createHash('sha256').update(readFileSync(full)).digest('hex')}`);
    }
  };
  visit(directory);
  return createHash('sha256').update(records.join('\n')).digest('hex');
}
const webBefore = productionWebs.map(digestTree);
await build();
if (!existsSync(path.join(output, 'index.html'))) throw new Error('Safe build did not create dist/index.html.');
const artifacts = [];
const visit = (directory) => {
  for (const name of readdirSync(directory)) {
    const full = path.join(directory, name);
    if (statSync(full).isDirectory()) visit(full);
    else artifacts.push(full);
  }
};
visit(output);
const forbiddenNames = artifacts.filter(file => /(?:reference-fixtures|approved-shell-fixtures)\.json$/i.test(file) || path.relative(output, file).split(path.sep).includes('demo'));
if (forbiddenNames.length) throw new Error(`Test fixture JSON was copied into the production build: ${forbiddenNames.join(', ')}`);
if (productionWebs.some((web, index) => digestTree(web) !== webBefore[index])) throw new Error('Safe frontend build modified a Python-served web directory; restore is not automatic, investigate before continuing.');
console.log(`Safe Vite build verified at ${output}. Python-served web directories are unchanged; fixture JSON assets are prohibited.`);
