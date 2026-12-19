export const codeQQueryKeys = {
  projects: (project: string) => ['codeq', 'projects', project] as const,
  tree: (projectId: string) => ['codeq', 'tree', projectId] as const,
  file: (projectId: string, path?: string) => ['codeq', 'file', projectId, ...(path ? [path] : [])] as const,
  run: (runId: string) => ['codeq', 'run', runId] as const,
};
