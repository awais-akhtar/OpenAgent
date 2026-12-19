/** Resolve the project selected by the current workspace URL or local preference. */
export const activeProject = (): string => {
  if (typeof window === 'undefined') return 'default';
  const linked = new URLSearchParams(window.location.search).get('project');
  if (linked) return linked;
  try { return localStorage.getItem('oa-project') || 'default'; }
  catch { return 'default'; }
};
