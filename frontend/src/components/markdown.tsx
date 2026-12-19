import type { ReactNode } from 'react';

/**
 * A small Markdown renderer for model-written text (chat replies, research
 * reports). It builds React elements only: raw HTML in the text is shown as
 * text, never parsed, and links are not made clickable.
 */
export function renderInlineMarkdown(value: string): ReactNode[] {
  const parts = value.split(/(`[^`]+`|\*\*[^*]+\*\*|__[^_]+__)/g).filter(Boolean);
  return parts.map((part, index) => {
    if (part.startsWith('`') && part.endsWith('`')) return <code key={index}>{part.slice(1, -1)}</code>;
    if ((part.startsWith('**') && part.endsWith('**')) || (part.startsWith('__') && part.endsWith('__'))) return <strong key={index}>{part.slice(2, -2)}</strong>;
    return <span key={index}>{part}</span>;
  });
}

export function renderMarkdown(text: string, options: { numberedLists?: boolean } = {}): ReactNode {
  const blocks: ReactNode[] = [];
  const lines = text.replace(/\r\n?/g, '\n').split('\n');
  let code: string[] = [];
  let language = '';
  let inCode = false;
  let list: string[] = [];
  let ordered: string[] = [];
  let orderedStart = 1;
  const flushList = () => { if (list.length) { blocks.push(<ul key={`list-${blocks.length}`}>{list.map((item, index) => <li key={index}>{renderInlineMarkdown(item)}</li>)}</ul>); list = []; } };
  const flushOrdered = () => { if (ordered.length) { blocks.push(<ol start={orderedStart} key={`olist-${blocks.length}`}>{ordered.map((item, index) => <li key={index}>{renderInlineMarkdown(item)}</li>)}</ol>); ordered = []; } };
  const flushCode = () => { blocks.push(<pre className="chat-code-block" key={`code-${blocks.length}`}><code data-language={language || undefined}>{code.join('\n')}</code></pre>); code = []; language = ''; };
  lines.forEach((line, index) => {
    if (inCode && /^`{3,}\s*$/.test(line.trimStart())) {
      flushCode();
      inCode = false;
      return;
    }
    if (!inCode && line.trimStart().startsWith('```')) {
      flushList(); flushOrdered();
      language = line.trim().slice(3).trim(); code = [];
      inCode = true;
      return;
    }
    if (inCode) { code.push(line); return; }
    const bullet = line.match(/^\s*[-*+]\s+(.*)$/);
    if (bullet) { flushOrdered(); list.push(bullet[1]); return; }
    flushList();
    const numbered = options.numberedLists ? line.match(/^\s*(\d+)[.)]\s+(.*)$/) : null;
    if (numbered) { if (!ordered.length) orderedStart = Number(numbered[1]); ordered.push(numbered[2]); return; }
    flushOrdered();
    const heading = line.match(/^\s*(#{1,6})\s+(.*)$/);
    if (heading) { blocks.push(<h3 key={`heading-${index}`}>{renderInlineMarkdown(heading[2])}</h3>); return; }
    if (!line.trim()) return;
    blocks.push(<p key={`paragraph-${index}`}>{renderInlineMarkdown(line)}</p>);
  });
  flushList(); flushOrdered(); if (inCode) flushCode();
  return blocks.length ? blocks : <p />;
}
