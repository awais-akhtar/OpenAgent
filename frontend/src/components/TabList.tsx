import { handleTabListKeyDown, tabIndex } from './tabKeyboard';

type TabListProps = {
  items: readonly string[];
  value: string;
  onChange: (value: string) => void;
  ariaLabel?: string;
};

export function TabList({ items, value, onChange, ariaLabel }: TabListProps) {
  return (
    <div className="tabs" role="tablist" aria-label={ariaLabel} onKeyDown={handleTabListKeyDown}>
      {items.map((item) => (
        <button
          key={item}
          type="button"
          role="tab"
          aria-selected={value === item}
          tabIndex={tabIndex(value === item)}
          className={`tab ${value === item ? 'active' : ''}`}
          onClick={() => onChange(item)}
        >
          {item}
        </button>
      ))}
    </div>
  );
}
