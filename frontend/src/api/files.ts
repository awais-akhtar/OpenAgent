export type FileReadErrors = {
  read?: string;
  encode?: string;
};

/** Read text with explicit failure and cancellation handling. */
export function readFileAsText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error(`Could not read ${file.name}.`));
    reader.onabort = () => reject(new Error(`Reading ${file.name} was cancelled.`));
    reader.onload = () => resolve(String(reader.result ?? ''));
    reader.readAsText(file);
  });
}

/** Read browser file or audio data and return its base64 body without the data URL prefix. */
export function readFileAsBase64(file: Blob, errors: FileReadErrors = {}): Promise<string> {
  const name = (file as Blob & { name?: string }).name;
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error(errors.read ?? `Could not read ${name || 'file'}.`));
    reader.onabort = () => reject(new Error(errors.read ?? `Reading ${name || 'file'} was cancelled.`));
    reader.onload = () => {
      const result = String(reader.result ?? '');
      const comma = result.indexOf(',');
      if (comma < 0) reject(new Error(errors.encode ?? `Could not encode ${name || 'file'}.`));
      else resolve(result.slice(comma + 1));
    };
    reader.readAsDataURL(file);
  });
}

/** Save a Blob to disk through a temporary anchor. The single download implementation used by every screen. */
export function downloadBlob(blob: Blob, filename: string) {
  const objectUrl = URL.createObjectURL(blob);
  const anchor = window.document.createElement('a');
  anchor.href = objectUrl;
  anchor.download = filename;
  try {
    window.document.body.append(anchor);
    anchor.click();
  } finally {
    anchor.remove();
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  }
}
