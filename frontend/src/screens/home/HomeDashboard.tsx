import { activeProject } from '../../api/projectContext';
import { useEffect, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Cpu, Database, HardDrive, MemoryStick, Server, ShieldCheck, Zap } from 'lucide-react';
import { apiGet } from '../../api/client';
import { asRecord, asRecords, finiteNumber } from '../../api/records';

type ObjectData = Record<string, unknown>;
type Sample = { at: number; cpu: number; memory: number };
const asObject = asRecord;
const asRows = asRecords<ObjectData>;
const percent = (value: unknown) => { const result = finiteNumber(value); return result === null ? null : Math.min(100, Math.max(0, result)); };
const formatPercent = (value: number | null) => value === null ? '—' : `${value.toFixed(1)}%`;
const formatGb = (value: unknown) => { const result = finiteNumber(value); return result === null ? '—' : `${result.toFixed(1)} GB`; };

function Gauge({ label, value }: { label: string; value: number | null }) {
  const radius = 44;
  const circumference = 2 * Math.PI * radius;
  const tone = value !== null && value >= 90 ? 'critical' : value !== null && value >= 75 ? 'warning' : 'normal';
  return <div className={`home-telemetry-gauge ${tone}`} role="meter" aria-label={`${label} utilization`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={value ?? undefined} aria-valuetext={value === null ? 'Measurement unavailable' : formatPercent(value)}>
    <svg viewBox="0 0 112 112" aria-hidden="true"><circle className="home-telemetry-gauge-track" cx="56" cy="56" r={radius}/><circle className="home-telemetry-gauge-value" cx="56" cy="56" r={radius} strokeDasharray={circumference} strokeDashoffset={circumference * (1 - (value ?? 0) / 100)}/></svg>
    <strong>{formatPercent(value)}</strong>
  </div>;
}

function Trend({ samples, field, label }: { samples: Sample[]; field: 'cpu' | 'memory'; label: string }) {
  const width = 460;
  const height = 76;
  const points = samples.map((sample, index) => `${samples.length < 2 ? 0 : index / (samples.length - 1) * width},${height - sample[field] / 100 * height}`).join(' ');
  return <div className="home-telemetry-trend" aria-label={label} role="img">
    {samples.length >= 2 && <svg viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" aria-hidden="true"><line x1="0" y1="38" x2={width} y2="38"/><polyline points={points}/></svg>}
  </div>;
}

function Meter({ title, value, detail, icon: Icon, samples, field }: { title: string; value: number | null; detail: string; icon: typeof Cpu; samples: Sample[]; field: 'cpu' | 'memory' }) {
  return <section className="card home-telemetry-meter" aria-label={`${title} meter`}>
    <div className="row gap6"><span className="square-icon sm blue"><Icon size={16}/></span><h2>{title}</h2></div>
    <div className="home-telemetry-reading"><Gauge label={title} value={value}/><p className="caption">{detail}</p></div>
    <Trend samples={samples} field={field} label={`${title} utilization from ${samples.length} measured samples`}/>
  </section>;
}

export function HomeDashboard() {
  const project = activeProject();
  const [windowMinutes, setWindowMinutes] = useState<1 | 5>(1);
  const [samples, setSamples] = useState<Sample[]>([]);
  const metricsQuery = useQuery({ queryKey: ['home-telemetry', 'metrics'], queryFn: ({ signal }) => apiGet<ObjectData>('/api/system/metrics', signal), refetchInterval: 3_000, retry: false });
  const healthQuery = useQuery({ queryKey: ['home-telemetry', 'health'], queryFn: async ({ signal }) => {
    const started = performance.now();
    const result = await apiGet<ObjectData>('/api/health', signal);
    return { ...result, latency_ms: Math.round(performance.now() - started) };
  }, refetchInterval: 10_000, retry: false });
  const setupQuery = useQuery({ queryKey: ['home-telemetry', 'model-setup'], queryFn: ({ signal }) => apiGet<ObjectData>('/api/local-ai/setup/status', signal), refetchInterval: 15_000, retry: false });
  const agentJobsQuery = useQuery({ queryKey: ['home-telemetry', 'agent-jobs', project], queryFn: ({ signal }) => apiGet<ObjectData>(`/api/agents/jobs?project=${encodeURIComponent(project)}&limit=20`, signal), refetchInterval: 5_000, retry: false });
  const modelJobsQuery = useQuery({ queryKey: ['home-telemetry', 'model-jobs'], queryFn: ({ signal }) => apiGet<ObjectData>('/api/local-ai/jobs?limit=20', signal), refetchInterval: 10_000, retry: false });
  const metrics = asObject(metricsQuery.data);
  const cpu = asObject(metrics.cpu);
  const memory = asObject(metrics.memory);
  const disk = asObject(metrics.disk);
  const platform = asObject(metrics.platform);
  const cpuPercent = percent(cpu.usage_percent);
  const memoryPercent = percent(memory.used_percent);
  const diskPercent = percent(disk.used_percent);
  useEffect(() => {
    if (!metricsQuery.dataUpdatedAt || cpuPercent === null || memoryPercent === null) return;
    setSamples(previous => previous.at(-1)?.at === metricsQuery.dataUpdatedAt ? previous : [...previous, { at: metricsQuery.dataUpdatedAt, cpu: cpuPercent, memory: memoryPercent }].slice(-100));
  }, [metricsQuery.dataUpdatedAt, cpuPercent, memoryPercent]);
  const visibleSamples = useMemo(() => samples.filter(sample => sample.at >= Date.now() - windowMinutes * 60_000), [samples, windowMinutes]);
  const health = asObject(healthQuery.data);
  const setup = asObject(setupQuery.data);
  const ollama = asObject(setup.ollama);
  const llamaCpp = asObject(setup.llamacpp);
  const agentJobs = asRows(asObject(agentJobsQuery.data).jobs);
  const modelJobs = asRows(asObject(modelJobsQuery.data).jobs);
  const jobRows: ObjectData[] = [...agentJobs.map(job => ({ ...job, source: 'Agent' })), ...modelJobs.map(job => ({ ...job, source: 'Model' }))];
  const activeJobs = jobRows.filter(job => ['queued', 'running', 'analysing', 'waiting_approval', 'pending'].includes(String(job.status ?? '').toLowerCase()));
  return <div className="page home-telemetry-page">
    <div className="home-telemetry-grid">
      <Meter title="CPU" value={cpuPercent} detail={`${finiteNumber(cpu.count) ?? '—'} logical cores · system utilization`} icon={Cpu} samples={visibleSamples} field="cpu"/>
      <Meter title="Memory" value={memoryPercent} detail={`${formatGb(memory.used_gb)} used of ${formatGb(memory.total_gb)}`} icon={MemoryStick} samples={visibleSamples} field="memory"/>
      <section className="card home-telemetry-meter" aria-label="Disk meter"><div className="row gap6"><span className="square-icon sm violet"><HardDrive size={16}/></span><h2>Local storage</h2></div><div className="home-telemetry-reading"><Gauge label="Disk" value={diskPercent}/><p className="caption">{formatGb(disk.free_gb)} free of {formatGb(disk.total_gb)}</p></div><div className="home-telemetry-disk"><Database size={19}/><span>OpenAgent data drive<br/><small>{String(platform.system ?? 'Local system')} {String(platform.release ?? '')}</small></span></div></section>
    </div>
    <div className="home-telemetry-controls"><span className="caption">Measured trend</span><div className="row gap6" role="group" aria-label="Trend window"><button type="button" className={`btn sm ${windowMinutes === 1 ? 'selected' : ''}`} aria-pressed={windowMinutes === 1} onClick={() => setWindowMinutes(1)}>1 min</button><button type="button" className={`btn sm ${windowMinutes === 5 ? 'selected' : ''}`} aria-pressed={windowMinutes === 5} onClick={() => setWindowMinutes(5)}>5 min</button></div><span className="caption">{visibleSamples.length} actual {visibleSamples.length === 1 ? 'sample' : 'samples'}</span></div>
    <div className="home-telemetry-lower">
      <section className="card home-telemetry-panel"><div className="section-head"><h2><Server size={18}/> Local runtime</h2></div>{setupQuery.isPending ? <p className="muted small">Checking local runtimes…</p> : <><div className="home-telemetry-runtime-row"><span>Ollama</span><strong>{setupQuery.isError ? 'Unavailable' : ollama.server_available === true ? 'Responding' : ollama.available === true ? 'Installed, not responding' : 'Unavailable'}</strong></div><div className="home-telemetry-runtime-row"><span>Selected model</span><strong>{setupQuery.isError ? 'Unavailable' : ollama.model_ready === true ? String(ollama.selected_model ?? ollama.model ?? 'Ready') : 'Not ready'}</strong></div><div className="home-telemetry-runtime-row"><span>llama.cpp</span><strong>{setupQuery.isError ? 'Unavailable' : llamaCpp.server_available === true ? 'Responding' : llamaCpp.available === true ? 'Installed' : 'Unavailable'}</strong></div></>}</section>
      <section className="card home-telemetry-panel"><div className="section-head"><h2><Zap size={18}/> Active execution</h2></div>{agentJobsQuery.isError || modelJobsQuery.isError ? <p className="muted small" role="status">Status unavailable</p> : agentJobsQuery.isPending || modelJobsQuery.isPending ? <p className="muted small">Checking active jobs…</p> : activeJobs.length ? activeJobs.slice(0, 5).map(job => <div className="home-telemetry-runtime-row" key={`${String(job.source)}-${String(job.id)}`}><span>{String(job.source)} · {String(job.goal ?? job.model_name ?? job.kind ?? job.id)}</span><strong>{String(job.status)}</strong></div>) : <p className="muted small">No Agent or model jobs are currently running.</p>}</section>
      <section className="card home-telemetry-panel"><div className="section-head"><h2><ShieldCheck size={18}/> Connection</h2></div><div className="home-telemetry-runtime-row"><span>OpenAgent backend</span><strong>{health.status === 'ok' ? 'Healthy' : healthQuery.isError ? 'Unavailable' : 'Checking'}</strong></div><div className="home-telemetry-runtime-row"><span>Local response time</span><strong>{finiteNumber(health.latency_ms) === null ? '—' : `${health.latency_ms} ms`}</strong></div><div className="home-telemetry-runtime-row"><span>Last health check</span><strong>{typeof health.checked_at === 'string' ? new Date(health.checked_at).toLocaleTimeString() : '—'}</strong></div></section>
    </div>
  </div>;
}
