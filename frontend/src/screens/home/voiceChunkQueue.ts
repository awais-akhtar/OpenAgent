/** Preserve recorder chunk order while bounding outstanding uploads. */
export function createVoiceChunkQueue(
  upload: (chunk: Blob) => Promise<void>,
  isActive: () => boolean,
  onError: (error: unknown) => void,
  limit = 32,
) {
  let tail = Promise.resolve();
  let pending = 0;
  let failed = false;
  return {
    enqueue(chunk: Blob) {
      if (!chunk.size || !isActive() || failed) return;
      if (pending >= limit) {
        failed = true;
        onError(new Error('Voice upload is too slow.'));
        return;
      }
      pending += 1;
      tail = tail.then(async () => {
        if (isActive() && !failed) await upload(chunk);
      }).catch(error => {
        if (!failed) { failed = true; onError(error); }
      }).finally(() => { pending -= 1; });
    },
    drain: () => tail,
  };
}
