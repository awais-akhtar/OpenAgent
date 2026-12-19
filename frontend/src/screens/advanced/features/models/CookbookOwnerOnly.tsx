import { LockKeyhole } from "lucide-react";
import { ApiError } from "../../../../api/client";
import { EmptyState } from "../../shared";

export const isForbidden = (error: unknown) => error instanceof ApiError && error.status === 403;

export function CookbookOwnerOnly() {
  return <section className="p-card"><EmptyState icon={LockKeyhole} title="Owner only" detail="The Model Cookbook starts and manages model servers on this computer, so only the owner of this installation can use it." /></section>;
}
