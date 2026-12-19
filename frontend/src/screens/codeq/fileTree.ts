/** Explorer ordering: every entry directly after its parent folder, siblings by name. */
export function orderTreeEntries<T extends { path?: unknown }>(entries: T[]): T[] {
  const parts = (entry: T) => String(entry.path ?? '').split('/');
  return [...entries].sort((left, right) => {
    const a = parts(left); const b = parts(right);
    for (let index = 0; index < Math.min(a.length, b.length); index += 1) {
      if (a[index] !== b[index]) return a[index] < b[index] ? -1 : 1;
    }
    return a.length - b.length;
  });
}

/** Left padding for an explorer row: root rows keep the row's own padding, each level adds 16px after 18px. */
export const treeIndent = (depth: number) => depth <= 0 ? 8 : 18 + (depth - 1) * 16;
