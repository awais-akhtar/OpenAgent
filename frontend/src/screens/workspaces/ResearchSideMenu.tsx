import { MoreHorizontal } from 'lucide-react';

export function ResearchSideMenu({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  return <details className="research-side-more"><summary role="button" className="icon-btn" aria-label="More research panels" title="More research panels"><MoreHorizontal className="icon sm"/></summary><div className="research-side-more-menu">{['Checkpoints', 'Graph'].map(item => <button key={item} type="button" role="tab" aria-selected={value === item} onClick={() => onChange(item)}>{item}</button>)}</div></details>;
}
