import { useEffect, useState, type ImgHTMLAttributes, type ReactNode } from 'react';
import { apiGetBlob } from '../api/client';

type AuthImageProps = Omit<ImgHTMLAttributes<HTMLImageElement>, 'src'> & { src: string; placeholder?: ReactNode };

/**
 * An image whose source is a backend route. A bare <img src> cannot send the Authorization header, so
 * `/api/...` sources are fetched through the API client and shown from a blob URL that is revoked on unmount.
 * Any other source (an external or data URL) is shown as a plain image.
 */
export function AuthImage({ src, placeholder = null, ...imageProps }: AuthImageProps) {
  const protectedSource = src.startsWith('/api/');
  const [loaded, setLoaded] = useState<{ src: string; url: string } | null>(null);
  const [credentialRevision, setCredentialRevision] = useState(0);

  useEffect(() => {
    setLoaded(null);
    if (!protectedSource) return undefined;
    const controller = new AbortController();
    let objectUrl: string | null = null;
    apiGetBlob(src, controller.signal).then(blob => {
      if (controller.signal.aborted) return;
      objectUrl = URL.createObjectURL(blob);
      setLoaded({ src, url: objectUrl });
    }, () => { /* the placeholder stays when the image cannot be loaded */ });
    const credentialsChanged = () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
      objectUrl = null;
      setLoaded(null);
      setCredentialRevision(revision => revision + 1);
    };
    window.addEventListener('openagent-api-credentials-changed', credentialsChanged);
    return () => {
      window.removeEventListener('openagent-api-credentials-changed', credentialsChanged);
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [src, protectedSource, credentialRevision]);

  if (!protectedSource) return <img src={src} {...imageProps} />;
  return loaded?.src === src ? <img src={loaded.url} {...imageProps} /> : <>{placeholder}</>;
}
