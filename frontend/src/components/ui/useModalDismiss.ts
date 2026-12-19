import { useEffect, useRef } from 'react';

// Escape and focus return for the hand-built modal layers (a backdrop plus a
// role="dialog" section). Radix dialogs already do this themselves. Open
// layers form a stack so Escape closes only the topmost one, for example a
// rename dialog opened over a details dialog.
const openLayers: Array<() => void> = [];

function closeTopLayer(event: KeyboardEvent) {
  if (event.key !== 'Escape' || event.defaultPrevented || !openLayers.length) return;
  event.preventDefault();
  event.stopPropagation();
  openLayers[openLayers.length - 1]();
}

/** While *open*, Escape calls *onClose*; on closing, focus returns to the control that opened it. */
export function useModalDismiss(open: boolean, onClose: () => void) {
  const close = useRef(onClose);
  close.current = onClose;
  // Read the opener while rendering the opening state: by the time effects run,
  // an autoFocus field inside the dialog has already taken focus.
  const opener = useRef<HTMLElement | null>(null);
  const wasOpen = useRef(false);
  if (open && !wasOpen.current) opener.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
  wasOpen.current = open;
  useEffect(() => {
    if (!open) return undefined;
    const returnTo = opener.current;
    const layer = () => close.current();
    openLayers.push(layer);
    if (openLayers.length === 1) document.addEventListener('keydown', closeTopLayer, true);
    return () => {
      const index = openLayers.indexOf(layer);
      if (index >= 0) openLayers.splice(index, 1);
      if (!openLayers.length) document.removeEventListener('keydown', closeTopLayer, true);
      if (returnTo?.isConnected) returnTo.focus();
    };
  }, [open]);
}
