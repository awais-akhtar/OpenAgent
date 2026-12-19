import { advancedScreenEndpoints, type AdvancedRoute, type JsonRecord } from "../../api/client";
import { activeProject } from "../../api/projectContext";
import { apiGet } from './common';

export const securityTabEndpoints: Record<string, Record<string, string> | null> = {
  Overview: { status: "/api/security/status" },
  Access: { status: "/api/security/status", grants: "/api/security/shares", egress: "/api/security/egress" },
  Sessions: { sessions: "/api/auth/sessions" },
  // The endpoint requires security:admin. Always constrain this workspace to
  // its explicit selected project; never make an unscoped audit request.
  Audit: { events: "/api/audit?project=default&limit=100" },
  Privacy: { reports: "/api/security/privacy-reports" },
  Retention: { retention: "/api/security/retention" },
  Secrets: { secrets: "/api/security/secrets" },
  Sandbox: { profiles: "/api/security/sandbox-profiles" },
};

export async function fetchSecurityScreenData(tab: string, signal?: AbortSignal): Promise<Record<string, JsonRecord>> {
  const endpoints = securityTabEndpoints[tab];
  if (!endpoints) return {};
  const project = encodeURIComponent(activeProject());
  const rows = await Promise.all(Object.entries(endpoints).map(async ([key, path]) => {
    const scopedPath = path.replace(/([?&]project=)default(?=&|$)/, `$1${project}`);
    return [key, await apiGet(scopedPath, signal)] as const;
  }));
  return Object.fromEntries(rows);
}

export function resolveAdvancedEndpoints(
  route: string,
  tab: string,
  selectedRoute: AdvancedRoute,
  isAdvanced: boolean,
): Record<string, string> | null {
  if (!isAdvanced) return null;
  if (route === "security") return securityTabEndpoints[tab] ?? null;

  const endpoints = advancedScreenEndpoints(selectedRoute, tab);
  if (route === "science" && tab === "Data") {
    return { ...(endpoints ?? {}), catalog: "/api/science/materials/catalog" };
  }
  if (route === "ultramodel" && ["Status", "Plans"].includes(tab)) {
    return { ...(endpoints ?? {}), manifests: "/api/ultra-model/manifests" };
  }
  return endpoints;
}

export function shouldShowBackendActions(route: string, isAdvanced: boolean): boolean {
  if (!isAdvanced || route === "security") return false;
  const specializedWorkspaces = ["assistant", "vault", "finetune", "g25advanced", "voiceconv", "modelserve", "factprovenance"];
  return !specializedWorkspaces.includes(route);
}
