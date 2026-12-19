import { CalendarDays, FileClock, Inbox, Mail, Pencil, Send, Settings2, Users } from 'lucide-react';
import { handleTabListKeyDown, tabIndex } from '../../../../components/tabKeyboard';

const destinations = [
  { tab: 'Inbox', label: 'Inbox', icon: Inbox },
  { tab: 'Sent', label: 'Sent', icon: Send },
  { tab: 'Drafts', label: 'Drafts', icon: FileClock },
  { tab: 'Scheduled', label: 'Scheduled', icon: Mail },
  { tab: 'Contacts', label: 'Contacts', icon: Users },
  { tab: 'Calendar', label: 'Calendar', icon: CalendarDays },
  { tab: 'Connected accounts', label: 'Accounts', icon: Settings2 },
] as const;

export function CommunicationsMailNav({ active, onChange }: { active: string; onChange: (tab: string) => void }) {
  return <aside className="communications-mail-nav" aria-label="Mail folders and tools">
    <button className="communications-compose" type="button" onClick={() => onChange('Drafts')}>
      <Pencil size={19} aria-hidden="true" />Compose
    </button>
    <div aria-label="Communications" role="tablist" onKeyDown={handleTabListKeyDown}>
      {destinations.map(({ tab, label, icon: Icon }) => <button
        className={`communications-mail-nav-item${active === tab ? ' active' : ''}`}
        key={tab}
        type="button"
        role="tab"
        aria-label={tab}
        aria-selected={active === tab}
        tabIndex={tabIndex(active === tab)}
        onClick={() => onChange(tab)}
      ><Icon size={18} aria-hidden="true" /><span>{label}</span></button>)}
    </div>
  </aside>;
}
