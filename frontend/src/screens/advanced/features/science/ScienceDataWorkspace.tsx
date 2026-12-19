import { advancedQueryKeys } from '../../../../api/queryKeys/advanced';
import { Answered } from "../../../../components/loadState";
import { useState } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { apiConnectionMessage, type JsonRecord } from "../../../../api/client";
import { activeProject } from "../../../../api/projectContext";
import { rowsOf, apiPost, ActionResult } from '../../shared';

export function ScienceDataWorkspace({ data }: { data?: Record<string, JsonRecord> }) {
  const client = useQueryClient();
  const [datasetId, setDatasetId] = useState("");
  const [allowExternal, setAllowExternal] = useState(false);
  const [licenseAccepted, setLicenseAccepted] = useState(false);
  const [feedback, setFeedback] = useState("");
  const catalog = rowsOf(data?.catalog?.datasets);
  const mutation = useMutation({
    mutationFn: ({ action }: { action: "import" | "analyse" }) => apiPost(`/api/science/materials/catalog/${action}`, { dataset_id: datasetId, allow_external: allowExternal, license_accepted: licenseAccepted, project: activeProject() }),
    onSuccess: async (_result, variables) => { setFeedback(variables.action === "import" ? "The backend recorded the catalog import result." : "The backend returned a dataset analysis."); await client.invalidateQueries({ queryKey: advancedQueryKeys.route("science") }); },
    onError: (error) => setFeedback(apiConnectionMessage(error)),
  });
  const submit = (action: "import" | "analyse") => {
    if (!datasetId || !licenseAccepted) return;
    const externalNote = allowExternal ? " External data retrieval is permitted by this request." : " External retrieval is disabled.";
    if (!window.confirm(`${action === "import" ? "Import" : "Analyse"} this public materials dataset?${externalNote} The service will also enforce dataset licensing.`)) return;
    setFeedback(""); mutation.mutate({ action });
  };
  return <section className="p-card"><div className="p-card-heading"><h3>Materials catalog</h3><Answered quiet><span className="p-fixture">{catalog.length} backend datasets</span></Answered></div>
    <p className="caption">Catalog metadata is bundled with the service. Importing or analysing a selection is a separate backend action; it does not claim experimental validation.</p>
    {!catalog.length ? <Answered><p className="muted small">No catalog datasets were returned by the backend.</p></Answered> : <label className="demo-form-field">Dataset<select className="select" value={datasetId} onChange={(event) => { setDatasetId(event.target.value); setLicenseAccepted(false); setAllowExternal(false); }}><option value="">Select a catalog dataset</option>{catalog.map((item, index) => <option key={String(item.dataset_id ?? item.id ?? index)} value={String(item.dataset_id ?? item.id ?? "")}>{String(item.name ?? item.title ?? item.dataset_id ?? "Dataset")} · {String(item.license ?? "license unavailable")}</option>)}</select></label>}
    <label className="row"><input type="checkbox" checked={allowExternal} onChange={(event) => setAllowExternal(event.target.checked)} />Allow external dataset retrieval for this operation</label>
    <label className="row"><input type="checkbox" checked={licenseAccepted} onChange={(event) => setLicenseAccepted(event.target.checked)} />I reviewed and accept the selected dataset license</label>
    <div className="row section-space"><button type="button" className="btn" disabled={mutation.isPending || !datasetId || !licenseAccepted} onClick={() => submit("import")}>{mutation.isPending ? "Working…" : "Import selected data"}</button><button type="button" className="btn primary" disabled={mutation.isPending || !datasetId || !licenseAccepted} onClick={() => submit("analyse")}>Analyse selected data</button></div>
    {feedback && <p className="caption" role={mutation.isError ? "alert" : "status"}>{feedback}</p>}{mutation.data && <ActionResult route="science" result={mutation.data} />}
  </section>;
}
