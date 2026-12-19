import { type LucideIcon, FileText, Code2, BookOpen, BarChart3, Bell } from 'lucide-react';
import { recordsAt, asRecord } from '../../api/records';

export const automationTabs = ["Overview", "Configuration", "Runs", "Settings"];

export const automationActionFields: Record<string, Array<{ key: string; label: string; multiline?: boolean; type?: string }>> = {
  add_event: [{ key: "title", label: "Title" }, { key: "content", label: "Content", multiline: true }, { key: "type", label: "Record type" }],
  run_agent: [{ key: "agent", label: "Agent ID" }, { key: "goal", label: "Goal", multiline: true }],
  search_context: [{ key: "query", label: "Search query" }],
  chat: [{ key: "message", label: "Message", multiline: true }, { key: "provider", label: "Provider" }],
  condition: [{ key: "condition", label: "Condition (JSON)", multiline: true }],
  file_read: [{ key: "path", label: "Workflow file path" }],
  file_list: [{ key: "path", label: "Workflow folder path" }],
  file_write: [{ key: "path", label: "Workflow file path" }, { key: "content", label: "Content", multiline: true }],
  spreadsheet_read: [{ key: "path", label: "CSV path" }],
  spreadsheet_write: [{ key: "path", label: "CSV path" }, { key: "rows", label: "Rows (JSON array)", multiline: true }],
  database_query: [{ key: "path", label: "Database path (__openagent__ for app database)" }, { key: "query", label: "Read-only SQL (SELECT)", multiline: true }],
  report_generate: [{ key: "path", label: "Report path" }, { key: "title", label: "Report title" }, { key: "sections", label: "Sections (JSON array)", multiline: true }],
  monitor_check: [{ key: "condition", label: "Condition (JSON)", multiline: true }, { key: "severity", label: "Severity" }, { key: "message", label: "Message" }],
  alert: [{ key: "severity", label: "Severity" }, { key: "message", label: "Message" }],
  browser_fetch: [{ key: "url", label: "URL", type: "url" }],
  api_request: [{ key: "url", label: "URL", type: "url" }, { key: "method", label: "HTTP method" }, { key: "body", label: "Request body (JSON)", multiline: true }],
  audit: [{ key: "audit_action", label: "Audit action" }, { key: "resource", label: "Resource" }, { key: "status", label: "Status" }],
};

export const initialAutomationStep = () => ({ action: "add_event", title: "", content: "", type: "automation" });

export const automationIcons: Record<string, LucideIcon> = { "file-text": FileText, code: Code2, "book-open": BookOpen, "chart-column": BarChart3, bell: Bell };

export function parseStepValue(key: string, value: string): unknown {
  const field = key === "condition" || key === "sections" || key === "rows" || key === "body";
  if (!field || !value.trim()) return value;
  try { return JSON.parse(value); } catch { throw new Error(`${key} must contain valid JSON.`); }
}

export function stepFieldText(value: unknown): string {
  return typeof value === "string" ? value : value == null ? "" : JSON.stringify(value, null, 2);
}

export function normalizeStepDrafts(steps: Record<string, unknown>[]): Record<string, unknown>[] {
  return steps.map(step => {
    const action = String(step.action ?? "");
    if (!automationActionFields[action]) throw new Error(`Unsupported workflow step: ${action || "missing action"}.`);
    const normalized: Record<string, unknown> = { action };
    for (const field of automationActionFields[action]) {
      const value = step[field.key];
      if (value !== undefined && value !== "") normalized[field.key] = typeof value === "string" ? parseStepValue(field.key, value) : value;
    }
    return normalized;
  });
}

export function stepResultRows(result: unknown): Record<string, unknown>[] {
  return recordsAt<Record<string, unknown>>(asRecord(result), "steps");
}
