import { ArrowRight, Layers3, Search, type LucideIcon } from 'lucide-react';
import { useState } from 'react';

type View = readonly [string, string, LucideIcon];
type Tool = { id: string; detail: string };

const groups: { name: string; tools: Tool[] }[] = [
  { name: 'Everyday', tools: [
    { id: 'home', detail: 'Live local telemetry and runtime' },
    { id: 'chat', detail: 'Conversations and projects' },
    { id: 'assistant', detail: 'Tasks, goals and priorities' },
    { id: 'agents', detail: 'Runs and collaboration' },
    { id: 'calendar', detail: 'Plan and schedule' },
  ] },
  { name: 'Create & research', tools: [
    { id: 'research', detail: 'Evidence and reports' },
    { id: 'files', detail: 'Documents and previews' },
    { id: 'knowledge', detail: 'Indexed project sources' },
    { id: 'codeq', detail: 'Coding and Git review' },
    { id: 'voice', detail: 'Recordings and transcripts' },
    { id: 'science', detail: 'Datasets and experiments' },
  ] },
  { name: 'Run & connect', tools: [
    { id: 'automations', detail: 'Scheduled workflows' },
    { id: 'communications', detail: 'Connected messages' },
    { id: 'scraper', detail: 'Permitted extraction jobs' },
    { id: 'finetune', detail: 'Datasets and training' },
    { id: 'engine', detail: 'Compute compatibility' },
  ] },
    { name: 'Platform & privacy', tools: [
    { id: 'models', detail: 'Providers and capabilities' },
    { id: 'security', detail: 'Access and audit' },
    { id: 'vault', detail: 'Protected credentials' },
    { id: 'twin', detail: 'Personal context' },
    { id: 'factprovenance', detail: 'Fact sources, retraction and restore' },
    { id: 'developer', detail: 'Integrations and APIs' },
  ] },
  { name: 'Media & models', tools: [
    { id: 'gallery', detail: 'Image library and editing' },
    { id: 'cookbook', detail: 'Model hosting and serving' },
    { id: 'ultramodel', detail: 'Ultra-scale inference control' },
    { id: 'personalos', detail: 'Personal workspace preferences' },
  ] },
  { name: 'Advanced services', tools: [
    { id: 'g25advanced', detail: 'Documents, graphs, retrieval and reasoning' },
    { id: 'voiceconv', detail: 'Multi-turn voice conversations' },
    { id: 'modelserve', detail: 'Serving plans and ultra-model sessions' },
    { id: 'readiness', detail: 'Service status and readiness' },
  ] },
];

export function ToolsScreen({ views }: { views: readonly View[] }) {
  const [query, setQuery] = useState('');
  const needle = query.trim().toLowerCase();
  const byId = new Map(views.map(view => [view[0], view]));
  const availableGroups = groups.map(group => ({
    name: group.name,
    tools: group.tools.flatMap(tool => {
      const view = byId.get(tool.id);
      return view ? [{ ...tool, view }] : [];
    }),
  }));
  const count = availableGroups.reduce((total, group) => total + group.tools.length, 0);
  const filteredGroups = availableGroups.map(group => ({
    ...group,
    tools: group.tools.filter(tool =>
      `${tool.id} ${tool.view[1]} ${tool.detail} ${group.name}`.toLowerCase().includes(needle)),
  })).filter(group => group.tools.length);

  return <div className="p-workspace p-hub">
    <header className="p-titlebar">
      <div><span className="p-kicker"><Layers3 className="icon xs"/>Browse workspace</span>
        <h1>All tools</h1><p>Everything you can do in OpenAgent, organised around your work.</p></div>
      <span className="p-fixture"><Layers3 className="icon xs"/>{count} existing feature views</span>
    </header>
    <label className="p-hub-search"><Search className="icon sm"/>
      <input value={query} onChange={event => setQuery(event.target.value)}
        placeholder="Find a tool or capability…" aria-label="Find a tool or capability"/>
      <span>{needle ? 'Filtered' : `${count} tools`}</span>
    </label>
    {filteredGroups.map(group => <section className="p-tools-group" key={group.name}>
      <div className="p-section-heading"><h2>{group.name}</h2>
        <span>{group.tools.length} {group.tools.length === 1 ? 'tool' : 'tools'}</span></div>
      <div className="p-tools-grid">{group.tools.map(({ id, detail, view: [, title, Icon] }) =>
        <button key={id} type="button" className="p-tool-link" data-nav={id}>
          <span className="square-icon"><Icon size={18}/></span>
          <span><strong>{id === 'assistant' ? 'Personal assistant' : title}</strong><small>{detail}</small></span>
          <ArrowRight className="icon sm" aria-hidden="true"/>
        </button>)}</div>
    </section>)}
    {needle && !filteredGroups.length && <div className="p-empty" role="status">
      <Search className="icon lg"/><h3>No matching tools</h3><p>Try another name or capability.</p>
    </div>}
  </div>;
}
