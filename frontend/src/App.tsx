import { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState, type MouseEvent } from 'react';
import { AnimatePresence, LazyMotion, domAnimation, m, useReducedMotion } from 'motion/react';
import {
  Activity, Layers3, Menu, ChevronLeft, ChevronRight, Search, Settings2,
  X, Bell, Sun, Moon, type LucideIcon,
} from 'lucide-react';
import * as Dialog from './components/ui/dialog';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useLocation, useNavigate } from 'react-router-dom';
import { resolveTheme, useWorkspaceState } from './state';
import { enc, apiGet, apiPost, apiConnectionMessage } from './api/client';
import { asRecords } from './api/records';
import { activeProject } from './api/projectContext';
import { viewHref } from './screens/operations/modelsModel';
import { ToolsScreen } from './screens/tools/ToolsScreen';
import { primary, titles, allViews, getView } from './navigation/views';

const HomeScreen = lazy(() => import('./screens/home/HomeDashboard').then(module => ({ default: module.HomeDashboard })));
const ChatScreen = lazy(() => import('./screens/home/HomeChat').then(module => ({ default: module.ChatScreen })));
const CodeQScreen = lazy(() => import('./screens/codeq/CodeQScreen').then(module => ({ default: module.CodeQScreen })));
const FilesScreen = lazy(() => import('./screens/workspaces/FilesScreen').then(module => ({ default: module.FilesScreen })));
const ResearchScreen = lazy(() => import('./screens/workspaces/ResearchScreen').then(module => ({ default: module.ResearchScreen })));
const KnowledgeScreen = lazy(() => import('./screens/workspaces/KnowledgeScreen').then(module => ({ default: module.KnowledgeScreen })));
const CalendarScreen = lazy(() => import('./screens/workspaces/CalendarScreen').then(module => ({ default: module.CalendarScreen })));
const AgentsScreen = lazy(() => import('./screens/operations/AgentsScreen').then(module => ({ default: module.AgentsScreen })));
const AutomationsScreen = lazy(() => import('./screens/operations/AutomationsScreen').then(module => ({ default: module.AutomationsScreen })));
const ModelsScreen = lazy(() => import('./screens/operations/ModelsScreen').then(module => ({ default: module.ModelsScreen })));
const SettingsScreen = lazy(() => import('./screens/operations/SettingsScreen').then(module => ({ default: module.SettingsScreen })));
const AdvancedScreen = lazy(() => import('./screens/advanced/AdvancedScreen'));

function SidebarLink({ id, label, Icon, currentView, collapsed, reduceMotion }: {
  id: string;
  label: string;
  Icon: LucideIcon;
  currentView: string;
  collapsed: boolean;
  reduceMotion: boolean;
}) {
  const active = currentView === id;
  return <button className={`nav-link ${active ? 'active' : ''}`} data-nav={id} aria-current={active ? 'page' : undefined} title={collapsed ? label : undefined}>
    {active && <m.span layoutId="active-navigation" className="nav-active-indicator" transition={reduceMotion ? { duration: 0 } : { type: 'spring', stiffness: 500, damping: 36 }} />}
    <Icon size={18} />
    <span className="nav-label">{label}</span>
  </button>;
}

export function App() {
  const location = useLocation();
  const navigate = useNavigate();
  const currentView = getView(location.search);
  const [mobileOpen, setMobileOpen] = useState(false);
  const [mobileLayout, setMobileLayout] = useState(() => typeof window !== 'undefined' && window.matchMedia?.('(max-width: 800px)').matches === true);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [notificationsOpen, setNotificationsOpen] = useState(false);
  const [query, setQuery] = useState('');
  const queryClient = useQueryClient();
  const project = activeProject();
  const navigationLatch = useRef<string | null>(null);
  const mobileMenuWasOpened = useRef(false);
  const collapsed = useWorkspaceState(state => state.collapsed);
  const toggleCollapsed = useWorkspaceState(state => state.toggleCollapsed);
  const theme = useWorkspaceState(state => state.theme);
  const setTheme = useWorkspaceState(state => state.setTheme);
  const reduceMotionPreference = useWorkspaceState(state => state.reduceMotion);
  const reduceMotion = useReducedMotion() || reduceMotionPreference;
  // The "system" setting shows as light or dark; the toggle follows what is shown.
  const shownTheme = resolveTheme(theme);
  const notificationsQuery = useQuery({
    queryKey: ['scheduler', 'notifications', project],
    queryFn: ({ signal }): Promise<{ notifications?: Record<string, unknown>[] }> => apiGet<{ notifications?: Record<string, unknown>[] }>(`/api/tasks/notifications?project=${enc(project)}&limit=50`, signal),
    enabled: notificationsOpen,
    retry: false,
    refetchInterval: notificationsOpen ? 30_000 : false,
  });
  const notifications = asRecords<Record<string, unknown>>(notificationsQuery.data?.notifications);
  const markNotificationReadMutation = useMutation({
    mutationFn: (id: string) => apiPost(`/api/tasks/notifications/${enc(id)}/read`, { project }),
    onSuccess: async () => { await queryClient.invalidateQueries({ queryKey: ['scheduler', 'notifications', project] }); },
  });
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const sidebarRef = useRef<HTMLElement>(null);

  const go = useCallback((id: string) => {
    if (!titles.has(id)) return;
    if (navigationLatch.current === id) return;
    navigationLatch.current = id;
    window.setTimeout(() => { navigationLatch.current = null; }, 0);
    navigate(viewHref(id));
    setMobileOpen(false);
    setPaletteOpen(false);
    setQuery('');
  }, [navigate]);

  useEffect(() => {
    setTheme(theme);
  // Apply the stored theme once at startup; subsequent changes are handled by the selector.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  useEffect(() => {
    if (theme !== 'system' || typeof window.matchMedia !== 'function') return;
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const update = () => setTheme('system');
    media.addEventListener?.('change', update);
    return () => media.removeEventListener?.('change', update);
  }, [setTheme, theme]);
  useEffect(() => {
    if (typeof window.matchMedia !== 'function') return;
    const media = window.matchMedia('(max-width: 800px)');
    const update = () => setMobileLayout(media.matches);
    update();
    media.addEventListener?.('change', update);
    return () => media.removeEventListener?.('change', update);
  }, []);
  // Cached server data belongs to the account that fetched it: after sign-in,
  // sign-out or a new token it must not be shown, even if the refetch fails.
  useEffect(() => {
    const dropAccountData = () => { void queryClient.resetQueries(); };
    window.addEventListener('openagent-api-credentials-changed', dropAccountData);
    return () => window.removeEventListener('openagent-api-credentials-changed', dropAccountData);
  }, [queryClient]);
  useEffect(() => {
    const openNotifications =() => setNotificationsOpen(true);
    window.addEventListener('openagent:open-notifications', openNotifications);
    return () => window.removeEventListener('openagent:open-notifications', openNotifications);
  }, []);
  useEffect(() => {
    if (mobileOpen) {
      sidebarRef.current?.querySelector<HTMLButtonElement>('.mobile-sidebar-close')?.focus();
      mobileMenuWasOpened.current = true;
    } else if (mobileMenuWasOpened.current && mobileLayout) {
      menuButtonRef.current?.focus();
      mobileMenuWasOpened.current = false;
    }
  }, [mobileLayout, mobileOpen]);
  useEffect(() => {
    document.title = `${titles.get(currentView) ?? 'OpenAgent'} · OpenAgent`;
  }, [currentView]);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault(); setPaletteOpen(true);
      }
      const target = event.target;
      // The code editor and terminal take typing through elements of their own.
      const isEditing = target instanceof HTMLElement && (target.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(target.tagName)
        || Boolean(target.closest('[role="textbox"], .monaco-editor, .xterm')));
      if (!isEditing && !event.metaKey && !event.ctrlKey && !event.altKey && event.key.toLowerCase() === 'n') {
        event.preventDefault(); go('chat');
      }
      if (event.key === 'Escape') { setPaletteOpen(false); setMobileOpen(false); }
    };
    window.addEventListener('keydown', onKey);
    const onOpenPalette = () => setPaletteOpen(true);
    window.addEventListener('openagent:open-command-palette', onOpenPalette);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('openagent:open-command-palette', onOpenPalette);
    };
  }, [go]);
  const filtered = useMemo(() => allViews.filter(([id, label]) => `${id} ${label}`.toLowerCase().includes(query.trim().toLowerCase())), [query]);

  const onContentClick = useCallback((event: MouseEvent<HTMLElement>) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const nav = target.closest<HTMLElement>('[data-nav]')?.dataset.nav;
    if (nav) go(nav);
  }, [go]);

  const page = (() => {
    switch (currentView) {
      case 'home': return <HomeScreen />;
      case 'chat': return <ChatScreen go={go} />;
      case 'codeq': return <CodeQScreen />;
      case 'files': return <FilesScreen go={go} />;
      case 'research': return <ResearchScreen />;
      case 'knowledge': return <KnowledgeScreen />;
      case 'calendar': return <CalendarScreen />;
      case 'agents': return <AgentsScreen />;
      case 'automations': return <AutomationsScreen />;
      case 'models': return <ModelsScreen />;
      case 'settings': return <SettingsScreen />;
      case 'tools': return <ToolsScreen views={allViews} />;
      default: return <AdvancedScreen route={currentView} />;
    }
  })();

  return <div className="app-shell"><div className="app-frame">
    <LazyMotion features={domAnimation}>
      <m.aside ref={sidebarRef} inert={mobileLayout && !mobileOpen} onClick={onContentClick} className={`sidebar ${collapsed ? 'collapsed' : ''} ${mobileOpen ? 'mobile-open' : ''}`} id="sidebar" animate={{ width: collapsed ? 72 : 170, flexBasis: collapsed ? 72 : 170 }} transition={reduceMotion ? { duration: 0 } : { type: 'spring', stiffness: 360, damping: 34 }} aria-label="Primary navigation">
        <div className="sidebar-top">
          <div className="brand"><span className="brand-mark" aria-hidden="true" /><div className="sidebar-copy"><strong>OpenAgent</strong><small>Local AI</small></div>
            <button className="icon-button sidebar-collapse" aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'} onClick={toggleCollapsed}>{collapsed ? <ChevronRight size={17} /> : <ChevronLeft size={17} />}</button>
          </div>
        </div>
        <div className="sidebar-scroll">
          <nav className="nav-group" aria-label="Main">
            {primary.map(([id, label, Icon]) => <SidebarLink key={id} id={id} label={label} Icon={Icon} currentView={currentView} collapsed={collapsed} reduceMotion={reduceMotion} />)}
            <SidebarLink id="tools" label="More tools" Icon={Layers3} currentView={currentView} collapsed={collapsed} reduceMotion={reduceMotion} />
          </nav>
        </div>
        <div className="sidebar-foot"><div className="row" style={{ gap: 4 }}><SidebarLink id="settings" label="Settings" Icon={Settings2} currentView={currentView} collapsed={collapsed} reduceMotion={reduceMotion} /><button className="icon-button" aria-label={shownTheme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'} title={shownTheme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'} onClick={() => setTheme(shownTheme === 'dark' ? 'light' : 'dark')}>{shownTheme === 'dark' ? <Sun size={16}/> : <Moon size={16}/>}</button></div></div>
        <button className="icon-button mobile-sidebar-close" aria-label="Close navigation" onClick={() => setMobileOpen(false)}><X size={18} /></button>
      </m.aside>
    </LazyMotion>
    <AnimatePresence>{mobileOpen && <m.button className="mobile-backdrop visible" aria-label="Close navigation" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: reduceMotion ? 0 : 0.18 }} onClick={() => setMobileOpen(false)} />}</AnimatePresence>
    <main className="main" inert={mobileLayout && mobileOpen}>
      <header className="topbar">
        <button ref={menuButtonRef} className="icon-button mobile-menu-button" aria-label="Open navigation" aria-expanded={mobileOpen} aria-controls="sidebar" onClick={() => setMobileOpen(true)}><Menu size={18} /></button>
      </header>
      <div className="content-area" id="content" onClick={onContentClick}>
        <LazyMotion features={domAnimation}>
          <AnimatePresence mode="wait" initial={false}>
            <m.div className={`reference-screen-motion ${currentView === 'agents' ? 'agent-screen-motion' : ''}`} key={currentView} initial={reduceMotion ? false : { opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: reduceMotion ? 0 : 0.2, ease: 'easeOut' }}>
              <Suspense fallback={<div className="page"><div className="skeleton" aria-label={`Loading ${titles.get(currentView)}`} /></div>}>
                {page}
              </Suspense>
            </m.div>
          </AnimatePresence>
        </LazyMotion>
      </div>
    </main>
    <Dialog.Root open={notificationsOpen} onOpenChange={setNotificationsOpen}>
      <Dialog.Portal>
        <AnimatePresence>
          {notificationsOpen && <Dialog.Overlay asChild><m.div className="second-app-dialog-overlay" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: reduceMotion ? 0 : 0.16 }} /></Dialog.Overlay>}
        </AnimatePresence>
        <Dialog.Content asChild>
          <m.div className="second-app-dialog notification-dialog" initial={reduceMotion ? false : { opacity: 0, y: -8, scale: 0.99 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: -5 }} transition={{ duration: reduceMotion ? 0 : 0.18 }}>
            <div className="notification-dialog-header"><div><Dialog.Title className="second-app-dialog-title">Notifications</Dialog.Title><Dialog.Description className="second-app-dialog-description">Updates recorded by OpenAgent on this installation.</Dialog.Description></div><button className="icon-button" aria-label="Refresh notifications" onClick={() => void notificationsQuery.refetch()} disabled={notificationsQuery.isFetching}><Activity size={15}/></button></div>
            {notificationsQuery.isLoading ? <div className="notification-state" role="status">Loading notifications…</div> : notificationsQuery.isError ? <div className="notification-state" role="alert"><p>{apiConnectionMessage(notificationsQuery.error)}</p><button className="btn sm" onClick={() => void notificationsQuery.refetch()}>Retry</button></div> : notifications.length ? <div className="notification-list" role="list">{notifications.map((item, index) => { const id = String(item.id ?? ''); const title = String(item.title ?? 'Notification'); return <article className="notification-item" role="listitem" key={id || index}><span className={`notification-level ${String(item.level ?? 'info')}`} aria-hidden="true"/><div className="notification-item-copy"><strong>{title}</strong>{typeof item.body === 'string' && item.body && <p>{item.body}</p>}<time>{String(item.created_at ?? '')}</time></div>{!item.read_at && <button className="notification-unread" type="button" disabled={!id || markNotificationReadMutation.isPending} onClick={() => markNotificationReadMutation.mutate(id)}>Mark read</button>}</article>; })}</div> : <div className="notification-state"><Bell size={18}/><strong>No notifications</strong><p>Task updates will appear here when the backend records them.</p></div>}
            {markNotificationReadMutation.error && <p className="notification-error" role="alert">{apiConnectionMessage(markNotificationReadMutation.error)}</p>}
          </m.div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
    <Dialog.Root open={paletteOpen} onOpenChange={setPaletteOpen}>
      <Dialog.Portal>
        <AnimatePresence>
          {paletteOpen && <Dialog.Overlay asChild><m.div className="second-app-dialog-overlay" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: reduceMotion ? 0 : 0.16 }} /></Dialog.Overlay>}
        </AnimatePresence>
        <Dialog.Content asChild>
          <m.div className="second-app-dialog" initial={reduceMotion ? false : { opacity: 0, y: -8, scale: 0.99 }} animate={{ opacity: 1, y: 0, scale: 1 }} exit={{ opacity: 0, y: -5 }} transition={{ duration: reduceMotion ? 0 : 0.18 }}>
            <Dialog.Title className="second-app-dialog-title">Search OpenAgent</Dialog.Title>
            <Dialog.Description className="second-app-dialog-description">Find a workspace.</Dialog.Description>
            <label className="second-search-input"><Search size={16} /><input autoFocus value={query} onChange={event => setQuery(event.currentTarget.value)} onKeyDown={event => { if (event.key === 'Enter' && !event.nativeEvent.isComposing && filtered[0]) { event.preventDefault(); go(filtered[0][0]); } }} placeholder="Search workspaces" /></label>
            <div className="second-search-results">{filtered.map(([id, label, Icon]) => <button key={id} className="nav-link" onClick={() => go(id)}><Icon size={16} /><span>{label}</span></button>)}</div>
            <Dialog.Close className="icon-button second-dialog-close" aria-label="Close search"><X size={16} /></Dialog.Close>
          </m.div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  </div></div>;
}
