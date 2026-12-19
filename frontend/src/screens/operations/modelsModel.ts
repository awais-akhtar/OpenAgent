import { recordsAt, asRecord } from '../../api/records';
import { activeProject } from '../../api/projectContext';
export { activeProject } from '../../api/projectContext';

export const modelTabs = ["All models", "Configured", "Local", "Setup needed"];

export const modelPanels = ["Inventory", "Setup activity", "Marketplace & runtime"];

export type ModelRow = Record<string, unknown>;

export const modelRows = (value: unknown, key: string): ModelRow[] => recordsAt<ModelRow>(asRecord(value), key);

export const modelRecord = (value: unknown): ModelRow => asRecord(value);

export const jobTerminal = (job: ModelRow) => ["completed", "failed", "cancelled"].includes(String(job.status ?? "").toLowerCase());

/** In-app address of a view. It carries the chosen project; the default project keeps a clean URL. */
export const viewHref = (view: string, params: Record<string, string> = {}) => {
  const project = activeProject();
  return `/?${new URLSearchParams({ view, ...params, ...(project === "default" ? {} : { project }) })}`;
};
