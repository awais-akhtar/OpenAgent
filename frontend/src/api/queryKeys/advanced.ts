import { activeProject } from '../projectContext';

/** Query keys shared by advanced workspace reads and mutations. */
export const advancedQueryKeys = {
  all: () => ['advanced-screen'] as const,
  route: (route: string) => ['advanced-screen', route] as const,
  tab: (route: string, tab: string) => ['advanced-screen', route, tab] as const,
  screen: (route: string, tab: string, project = activeProject()) =>
    ['advanced-screen', route, tab, project] as const,
};
