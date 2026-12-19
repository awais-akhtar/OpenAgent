import {
  Activity, BookOpen, CalendarDays, CheckCircle2, Code2, Cpu, FlaskConical,
  Folder, Globe2, House, Image, Layers3, LockKeyhole, Mail, MessageCircle,
  Mic, Network, Package, BookMarked, Search, Settings2, Shield,
  SlidersHorizontal, Terminal, Workflow, User, Zap,
} from 'lucide-react';

export const primary = [
  ['home', 'Home', House], ['chat', 'Chat', MessageCircle], ['codeq', 'CodeQ', Code2],
  ['agents', 'Agents', Network], ['research', 'Research', Search], ['files', 'Files', Folder],
  ['automations', 'Automations', Workflow], ['calendar', 'Calendar', CalendarDays], ['models', 'Models', Package],
] as const;
export const advanced = [
  ['knowledge', 'Knowledge', BookOpen], ['voice', 'Voice', Mic], ['assistant', 'Assistant', CheckCircle2],
  ['communications', 'Communications', Mail], ['security', 'Security', Shield], ['developer', 'Developer', Terminal],
  ['engine', 'Adaptive engine', Cpu], ['science', 'Scientific AI', FlaskConical], ['twin', 'Personal context', Activity],
  ['vault', 'Vault', LockKeyhole], ['scraper', 'Web scraper', Globe2], ['finetune', 'Fine-tuning', SlidersHorizontal],
  ['gallery', 'Image Studio', Image], ['cookbook', 'Model Cookbook', BookMarked],
  ['ultramodel', 'Ultra Model', Zap], ['personalos', 'Personal OS', User], ['readiness', 'Production Readiness', Zap],
  ['g25advanced', 'Advanced AI', Layers3], ['voiceconv', 'Voice conversations', Mic], ['modelserve', 'Model serving', Cpu],
  ['factprovenance', 'Fact provenance', Activity],
] as const;
export const titles = new Map<string, string>([...primary, ...advanced].map(([id, name]) => [id, name]));
titles.set('settings', 'Settings');
titles.set('tools', 'All tools');
export const allViews = [...primary, ...advanced, ['settings', 'Settings', Settings2], ['tools', 'All tools', Layers3]] as const;

export const getView = (search: string) => {
  const requested = new URLSearchParams(search).get('view') || 'home';
  return titles.has(requested) ? requested : 'home';
};

