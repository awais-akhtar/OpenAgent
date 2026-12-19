import { create } from 'zustand';

export type ThemeMode = 'light' | 'dark' | 'system';
const STORAGE_THEME = 'oa-second-theme';
const STORAGE_REDUCE_MOTION = 'oa-second-reduce-motion';

function resolveTheme(theme: ThemeMode): 'light' | 'dark' {
  if (theme !== 'system') return theme;
  if (typeof window === 'undefined' || typeof window.matchMedia !== 'function') return 'light';
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function readBoolean(key: string, fallback: boolean) {
  try {
    const stored = localStorage.getItem(key);
    return stored === null ? fallback : stored === 'true';
  } catch { return fallback; }
}

type WorkspaceState = {
  collapsed: boolean;
  theme: ThemeMode;
  reduceMotion: boolean;
  setCollapsed: (collapsed: boolean) => void;
  toggleCollapsed: () => void;
  setTheme: (theme: ThemeMode) => void;
  setReduceMotion: (reduceMotion: boolean) => void;
};

const readTheme = (): ThemeMode => {
  try {
    const stored = localStorage.getItem(STORAGE_THEME);
    return stored === 'dark' || stored === 'light' || stored === 'system' ? stored : 'light';
  } catch {
    return 'light';
  }
};

export const useWorkspaceState = create<WorkspaceState>((set) => ({
  collapsed: false,
  theme: readTheme(),
  reduceMotion: readBoolean(STORAGE_REDUCE_MOTION, false),
  setCollapsed: (collapsed) => set({ collapsed }),
  toggleCollapsed: () => set((state) => ({ collapsed: !state.collapsed })),
  setTheme: (theme) => {
    try { localStorage.setItem(STORAGE_THEME, theme); } catch { /* Theme still updates for this session. */ }
    const resolved = resolveTheme(theme);
    if (typeof document !== 'undefined') document.documentElement.dataset.theme = resolved;
    set({ theme });
  },
  setReduceMotion: (reduceMotion) => {
    try { localStorage.setItem(STORAGE_REDUCE_MOTION, String(reduceMotion)); } catch { /* Session preference still applies. */ }
    set({ reduceMotion });
  },
}));

export { resolveTheme };
