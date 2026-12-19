import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const root = fileURLToPath(new URL('../', import.meta.url));
export const pins = JSON.parse(fs.readFileSync(new URL('toolchain.json', import.meta.url)));
export const sha256 = bytes => createHash('sha256').update(bytes).digest('hex');
export const fileHash = name => sha256(fs.readFileSync(name));

export function pinnedTools(...groups) {
  const result = {};
  const dirs = (process.env.PATH || '').split(path.delimiter).filter(Boolean);
  dirs.push(path.resolve(root, '../clspv/build/bin'));
  for (const group of groups) {
    for (const [name, hash] of Object.entries(pins[group].sha256)) {
      const file = dirs.map(dir => path.resolve(dir, name)).find(p => fs.existsSync(p));
      assert.ok(file, 'Missing ' + name);
      assert.equal(fileHash(file), hash, 'Unpinned binary ' + file);
      result[name] = file;
    }
  }
  return result;
}
