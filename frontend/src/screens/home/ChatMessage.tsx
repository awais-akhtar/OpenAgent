import { Check, Copy, MoreHorizontal, ThumbsUp } from 'lucide-react';
import { renderMarkdown } from '../../components/markdown';

export type ChatLineWithId = {
  role: 'user' | 'assistant';
  text: string;
  createdAt?: string;
  id?: string;
  serverId?: string;
};

type Props = {
  line: ChatLineWithId;
  index: number;
  last: boolean;
  conversationId: string;
  streaming: boolean;
  waiting: boolean;
  actionId: string;
  copyState: { id: string; ok: boolean | null } | null;
  toggleActions: (id: string) => void;
  closeActions: () => void;
  copy: (id: string, text: string) => void;
  speak: (text: string) => void;
  regenerate: (index: number) => void;
  search: (line: ChatLineWithId) => void;
};

export function ChatMessage(props: Props) {
  const { line, index, streaming, actionId, copyState } = props;
  const copied = copyState?.id === (line.id || String(index)) ? copyState : null;
  const copyLabel = copied ? (copied.ok === null ? 'Copying…' : copied.ok ? 'Copied' : 'Copy failed') : 'Copy message';
  const time = line.createdAt ? new Date(line.createdAt) : null;
  return <article className={`chat-message chat-message-${line.role}`}>
    <span className={`avatar ${line.role === 'assistant' ? 'blue' : ''}`}>{line.role === 'user' ? 'Y' : '◉'}</span>
    <div className="flex1">
      <div className="message-head">
        <strong>{line.role === 'user' ? 'You' : 'OpenAgent'}</strong><small>{line.role}</small>
        <time>{time && Number.isFinite(time.getTime()) ? time.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' }) : ''}</time>
        <button type="button" className="icon-button" aria-label={`Actions for ${line.role} message ${index + 1}`}
          aria-expanded={Boolean(line.id && actionId === line.id)} disabled={!props.conversationId || !line.id || streaming}
          onClick={() => props.toggleActions(line.id || '')}><MoreHorizontal size={15}/></button>
      </div>
      <div className="message-body">
        {line.text && (line.role === 'assistant' ? renderMarkdown(line.text) : <p>{line.text}</p>)}
        {props.waiting && streaming && line.role === 'assistant' && props.last &&
          <div className="chat-generation-indicator" role="status"><span aria-hidden="true"/>Thinking…</div>}
      </div>
      {line.role === 'assistant' && <div className="message-actions">
        <button type="button" className="icon-button" aria-label={copyLabel} title={copyLabel} disabled={!line.text}
          onClick={() => props.copy(line.id || String(index), line.text)}>{copied?.ok ? <Check size={14}/> : <Copy size={14}/>}</button>
        <button type="button" className="icon-button" aria-label="Useful response" disabled title="Feedback is not available yet"><ThumbsUp size={14}/></button>
        <button type="button" className="icon-button" aria-label="More actions" aria-expanded={Boolean(line.id && actionId === line.id)}
          disabled={!line.serverId || streaming} onClick={() => props.toggleActions(line.id || '')}><MoreHorizontal size={14}/></button>
      </div>}
      {line.id && actionId === line.id && <div className="chat-message-menu" role="menu" aria-label={`Actions for ${line.role} message`}>
        <button type="button" role="menuitem" onClick={() => { props.closeActions(); props.speak(line.text); }}>Read aloud</button>
        <button type="button" role="menuitem" onClick={() => props.regenerate(index)}>Regenerate response</button>
        <button type="button" role="menuitem" onClick={() => props.search(line)}>Search web</button>
      </div>}
    </div>
  </article>;
}
