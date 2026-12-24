// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { BrushCleaningIcon } from "@/lib/brush-cleaning-icon";
import { ChevronLeftStandardIcon, ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { useIsAccountOwner } from "@/features/auth";
import { resolveSettingsTab, settingsTabVisible } from "./settings-tab-visibility";
import { Button } from "@/components/ui/button";
import { DropdownGlowContext } from "@/components/ui/dropdown-glow";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { type TranslationKey, useT } from "@/i18n";
import { useHubSource } from "@/lib/hf-endpoint";
import { MicIcon } from "@/lib/mic-icon";
import { cn } from "@/lib/utils";
import { useFullInstallUpgrade } from "@/hooks/use-full-install-upgrade";
import { useScrollFades } from "@/hooks/use-scroll-fades";
import { ListScrollbar } from "@/components/assistant-ui/composer-model-picker/list-scrollbar";
import { useUiSpaceScale } from "@/hooks/use-ui-space-scale";
import { scheduleIdleTask } from "@/lib/schedule-idle-task";
import {
  Download01Icon,
  Refresh01Icon,
  Cursor02Icon,
  ApiIcon,
  BotIcon,
  Cancel01Icon,
  CancelCircleIcon,
  CloudIcon,
  ComputerTerminal01Icon,
  DatabaseSettingIcon,
  EnergyRectangleIcon,
  InternetIcon,
  HelpCircleIcon,
  HomeWifiIcon,
  LibrariesIcon,
  Search01Icon,
  UserCircleIcon,
  MaskTheater02Icon,
} from "@hugeicons/core-free-icons";
import { ShieldCogIcon } from "@/lib/shield-cog-icon";
import {
  AssistantIcon,
  ChipIcon,
  FileSearchIcon,
  MessageCircleIcon,
  PersonalizationIcon,
  Settings01Icon,
} from "@/lib/hugeicons-derived";
import { ConnectorPlugIcon } from "@/lib/plug-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { motion, useReducedMotion } from "motion/react";
import {
  Component,
  type ComponentType,
  type FC,
  type ReactNode,
  type RefObject,
  Suspense,
  lazy,
  memo,
  useCallback,
  useDeferredValue,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import { DIALOG_SETTINGS_SEARCH_INDEX as SETTINGS_SEARCH_INDEX } from "./dialog-search-index";
import { foldSearchText, searchTerms } from "@/lib/search-match";
import {
  renderedSearchEntries,
  searchRowMatches,
  searchTabMatches,
  settingsSearchRows,
} from "./settings-search";
import {
  type SettingsTab,
  useSettingsDialogStore,
} from "./stores/settings-dialog-store";

interface SettingsPanelProps {
  searchEntry?: string;
}

// Loaded on first view so panels do not run before first paint; also drives the prefetch.
const TAB_LOADERS = {
  accounts: () =>
    import("./tabs/accounts-tab").then((m) => ({ default: m.AccountsTab })),
  general: () =>
    import("./tabs/general-tab").then((m) => ({ default: m.GeneralTab })),
  profile: () =>
    import("./tabs/profile-tab").then((m) => ({ default: m.ProfileTab })),
  appearance: () =>
    import("./tabs/appearance-tab").then((m) => ({ default: m.AppearanceTab })),
  resources: () =>
    import("./tabs/resources-tab").then((m) => ({ default: m.ResourcesTab })),
  chat: () => import("./tabs/chat-tab").then((m) => ({ default: m.ChatTab })),
  characters: () =>
    import("./tabs/characters-tab").then((m) => ({ default: m.CharactersTab })),
  assistants: () =>
    import("./tabs/assistants-tab").then((m) => ({ default: m.AssistantsTab })),
  personalization: () =>
    import("./tabs/personalization-tab").then((m) => ({
      default: m.PersonalizationTab,
    })),
  sandbox: () =>
    import("./tabs/sandbox-tab").then((m) => ({ default: m.SandboxTab })),
  browser: () =>
    import("./tabs/browser-tab").then((m) => ({ default: m.BrowserTab })),
  "computer-use": () =>
    import("./tabs/computer-use-tab").then((m) => ({ default: m.ComputerUseTab })),
  voice: () =>
    import("./tabs/voice-tab").then((m) => ({ default: m.VoiceTab })),
  connections: () =>
    import("./tabs/connections-tab").then((m) => ({
      default: m.ConnectionsTab,
    })),
  connectors: () => import("@/features/connectors").then((m) => m.loadConnectorsPage()),
  library: () =>
    import("./tabs/library-tab").then((m) => ({ default: m.LibraryTab })),
  data: () => import("./tabs/data-tab").then((m) => ({ default: m.DataTab })),
  "import-export": () =>
    import("./tabs/import-export-tab").then((m) => ({
      default: m.ImportExportTab,
    })),
  knowledge: () =>
    import("./tabs/knowledge-tab").then((m) => ({ default: m.KnowledgeTab })),
  "keyboard-shortcuts": () =>
    import("./tabs/keyboard-shortcuts-tab").then((m) => ({
      default: m.KeyboardShortcutsTab,
    })),
  "api-keys": () =>
    import("./tabs/api-keys-tab").then((m) => ({ default: m.ApiKeysTab })),
  "remote-lan": () =>
    import("./tabs/remote-lan-tab").then((m) => ({ default: m.RemoteLanTab })),
  agents: () =>
    import("./tabs/agents-tab").then((m) => ({ default: m.AgentsTab })),
  debugging: () =>
    import("./tabs/debugging-tab").then((m) => ({ default: m.DebuggingTab })),
  about: () =>
    import("./tabs/about-tab").then((m) => ({ default: m.AboutTab })),
} satisfies Record<SettingsTab, () => Promise<{ default: FC<SettingsPanelProps> }>>;

// Arrived panel modules (render without suspending) and requests in flight.
const loadedTabs: Partial<Record<SettingsTab, FC<SettingsPanelProps>>> = {};
const tabRequests: Partial<
  Record<SettingsTab, Promise<{ default: FC<SettingsPanelProps> }>>
> = {};

function loadTab(id: SettingsTab): Promise<{ default: FC<SettingsPanelProps> }> {
  let request = tabRequests[id];
  if (!request) {
    request = TAB_LOADERS[id]().then(
      (m) => {
        loadedTabs[id] = m.default;
        return m;
      },
      (error: unknown) => {
        // Not kept: a failed prefetch must not become the panel's own load, which tries afresh.
        tabRequests[id] = undefined;
        throw error;
      },
    );
    tabRequests[id] = request;
  }
  return request;
}

// It warms panels nobody asked for yet, so a failed chunk must not surface as a rejection.
function prefetchTab(id: SettingsTab): boolean {
  if (loadedTabs[id] || tabRequests[id]) {
    return false;
  }
  loadTab(id).catch(() => undefined);
  return true;
}

function lazyTabs(): Record<SettingsTab, ComponentType<SettingsPanelProps>> {
  const out = {} as Record<SettingsTab, ComponentType<SettingsPanelProps>>;
  for (const id of Object.keys(TAB_LOADERS) as SettingsTab[]) {
    out[id] = lazy(() => loadTab(id));
  }
  return out;
}

const LAZY_TABS = lazyTabs();
// Panels already shown once; a first view paints the dialog first and the panel right after.
const shownTabs = new Set<SettingsTab>();
// Past the first paint and the chat's history load.
const STARTUP_PREFETCH_DELAY_MS = 3000;
// The other panels load once per page, one per idle slot after an open.
const tabsLeftToPrefetch: SettingsTab[] = Object.keys(TAB_LOADERS) as SettingsTab[];

/** Marks the panel that has committed, from inside Suspense: while a panel is still loading its
 *  fallback replaces this whole subtree, so the marker is absent. A hidden empty element (no box,
 *  no text) rather than an effect on the pane: the pane's ref is not attached yet when a child's
 *  layout effect runs on first open. The long-chat gate's Settings sweep waits on it. */
function PanelCommitted({ tab, children }: { tab: SettingsTab; children: ReactNode }) {
  useLayoutEffect(() => {
    shownTabs.add(tab);
  }, [tab]);
  return (
    <>
      <span hidden aria-hidden="true" data-settings-panel-ready={tab} />
      {children}
    </>
  );
}

interface PanelBoundaryProps {
  tab: SettingsTab;
  message: string;
  reloadLabel: string;
  children: ReactNode;
}

interface PanelBoundaryState {
  tab: SettingsTab;
  failed: boolean;
}

/**
 * Nothing above this root dialog catches a failed panel import. Reload rather than retry: the
 * module map caches the failure (whatwg/html#6768), while no-store index.html gets new chunk names.
 */
class SettingsPanelBoundary extends Component<
  PanelBoundaryProps,
  PanelBoundaryState
> {
  state: PanelBoundaryState = { tab: this.props.tab, failed: false };

  static getDerivedStateFromError(): Partial<PanelBoundaryState> {
    return { failed: true };
  }

  // One panel's failure must not hold the other tabs.
  static getDerivedStateFromProps(
    props: PanelBoundaryProps,
    state: PanelBoundaryState,
  ): Partial<PanelBoundaryState> | null {
    return props.tab === state.tab ? null : { tab: props.tab, failed: false };
  }

  render() {
    if (!this.state.failed) {
      return this.props.children;
    }
    return (
      <div
        data-settings-panel-failed=""
        className="flex min-h-40 flex-1 flex-col items-center justify-center gap-3 text-center"
      >
        <p className="text-muted-foreground text-sm">{this.props.message}</p>
        <Button
          variant="outline"
          size="sm"
          onClick={() => {
            window.location.reload();
          }}
        >
          <HugeiconsIcon icon={Refresh01Icon} className="size-3.5" />
          {this.props.reloadLabel}
        </Button>
      </div>
    );
  }
}

interface TabDef {
  id: SettingsTab;
  labelKey: TranslationKey;
  icon?: typeof Settings01Icon;
  iconComponent?: FC<{ className?: string }>;
  badgeKey?: TranslationKey;
}

const TABS: TabDef[] = [
  { id: "general", labelKey: "settings.tabs.general", icon: Settings01Icon },
  {
    id: "profile",
    labelKey: "settings.tabs.profile",
    icon: UserCircleIcon,
  },
  {
    id: "appearance",
    labelKey: "settings.tabs.appearance",
    icon: BrushCleaningIcon,
  },
  {
    id: "resources",
    labelKey: "settings.tabs.resources",
    icon: ChipIcon,
  },
  {
    id: "chat",
    labelKey: "settings.tabs.chat",
    icon: MessageCircleIcon,
  },
  {
    id: "personalization",
    labelKey: "settings.tabs.personalization",
    icon: PersonalizationIcon,
  },
  {
    id: "import-export",
    labelKey: "settings.tabs.importExport",
    icon: Download01Icon,
  },
  {
    id: "data",
    labelKey: "settings.tabs.data",
    icon: DatabaseSettingIcon,
  },
  {
    id: "sandbox",
    labelKey: "settings.tabs.sandbox",
    icon: ShieldCogIcon,
  },
  {
    id: "connectors",
    labelKey: "settings.tabs.connectors",
    icon: ConnectorPlugIcon,
    badgeKey: "shell.navigation.newBadge",
  },
  {
    id: "api-keys",
    labelKey: "settings.tabs.apiKeys",
    icon: ApiIcon,
  },
  {
    id: "remote-lan",
    labelKey: "settings.tabs.remoteLan",
    icon: HomeWifiIcon,
  },
  {
    id: "connections",
    labelKey: "settings.tabs.connections",
    icon: CloudIcon,
  },
  {
    id: "accounts",
    labelKey: "settings.tabs.accounts",
    icon: UserCircleIcon,
  },
  {
    id: "agents",
    labelKey: "settings.tabs.agents",
    icon: BotIcon,
  },
  {
    id: "voice",
    labelKey: "settings.tabs.voice",
    iconComponent: MicIcon,
  },
  {
    id: "browser",
    labelKey: "browser.settingsTitle",
    icon: InternetIcon,
  },
  {
    id: "computer-use",
    labelKey: "computerUse.settings.title",
    icon: Cursor02Icon,
  },
  {
    id: "characters",
    labelKey: "settings.tabs.characters",
    icon: MaskTheater02Icon,
  },
  {
    id: "assistants",
    labelKey: "settings.tabs.assistants",
    icon: AssistantIcon,
  },
  {
    id: "keyboard-shortcuts",
    labelKey: "settings.tabs.keyboardShortcuts",
    icon: EnergyRectangleIcon,
  },
  {
    id: "library",
    labelKey: "shell.navigation.library",
    icon: LibrariesIcon,
  },
  {
    id: "knowledge",
    labelKey: "settings.tabs.knowledge",
    icon: FileSearchIcon,
  },
  {
    id: "debugging",
    labelKey: "settings.tabs.debugging",
    icon: ComputerTerminal01Icon,
  },
  { id: "about", labelKey: "settings.tabs.about", icon: HelpCircleIcon },
];

/** Rail groups; within one, tabs keep their TABS order. */
export const SETTINGS_NAV_GROUPS: {
  headingKey: TranslationKey | null;
  ids: SettingsTab[];
}[] = [
  {
    headingKey: null,
    ids: [
      "general",
      "profile",
      "appearance",
      "resources",
      "chat",
      "personalization",
      "voice",
      "browser",
      "keyboard-shortcuts",
    ],
  },
  {
    headingKey: "settings.navGroups.connections",
    ids: ["connectors", "api-keys", "remote-lan", "connections", "agents"],
  },
  {
    headingKey: "settings.navGroups.assistants",
    ids: ["computer-use", "characters", "assistants"],
  },
  {
    headingKey: "settings.navGroups.dataAccess",
    ids: ["import-export", "data", "sandbox", "accounts", "library", "knowledge"],
  },
  { headingKey: null, ids: ["debugging", "about"] },
];


/** Stack below sm (608px: 640px less the 2rem margin) scaled by the UI. */
function useStackedLayout(): boolean {
  const width = 608 * useUiSpaceScale();
  const query = `(width < ${width + 32}px)`;
  const narrow = useSyncExternalStore(
    (onChange) => {
      const list = window.matchMedia(query);
      list.addEventListener("change", onChange);
      return () => list.removeEventListener("change", onChange);
    },
    () => window.matchMedia(query).matches,
    () => false,
  );
  return width > 1000 || narrow;
}

interface PendingScroll {
  tab: SettingsTab;
  entry: string;
}

interface SettingsPanelPaneProps {
  activeTab: SettingsTab;
  isOwner: boolean;
  pendingScroll: PendingScroll | null;
  onPendingScrollDone: () => void;
  scrollRef: RefObject<HTMLDivElement | null>;
}

/** The active tab's panel, mounted with the dialog content and memoised against its re-renders. */
const SettingsPanelPane = memo(function SettingsPanelPane({
  activeTab,
  isOwner,
  pendingScroll,
  onPendingScrollDone,
  scrollRef,
}: SettingsPanelPaneProps) {
  const t = useT();
  const requestedTab = resolveSettingsTab(activeTab, isOwner);
  // Deferred so the nav highlight updates first; null only for a tab's first view.
  const deferredTab = useDeferredValue<SettingsTab | null>(
    requestedTab,
    shownTabs.has(requestedTab) ? undefined : null,
  );
  const panelTab = deferredTab === null ? null : resolveSettingsTab(deferredTab, isOwner);
  // A module that has already arrived renders directly: lazy() would still suspend once on it.
  // Picked once per tab while mounted, so the panel's component type never changes under it.
  const Tab = useMemo(
    () => (panelTab === null ? null : (loadedTabs[panelTab] ?? LAZY_TABS[panelTab])),
    [panelTab],
  );

  // Shared scroller: reset per tab. panelTab, not activeTab, so the old panel does not jump mid-defer.
  // Not on mount or for the first panel: the scroller mounts with the dialog, already at the top.
  const scrolledTabRef = useRef(panelTab);
  useLayoutEffect(() => {
    const previous = scrolledTabRef.current;
    if (previous === panelTab) {
      return;
    }
    scrolledTabRef.current = panelTab;
    if (previous !== null) {
      scrollRef.current?.scrollTo({ top: 0, behavior: "instant" });
    }
  }, [panelTab, scrollRef]);

  // Panels render deferred and load lazily, so observe until the target row exists.
  useEffect(() => {
    if (!pendingScroll) {
      return;
    }
    // Wait for the destination tab, or a same-named row in the previous tab could match.
    if (panelTab !== pendingScroll.tab) {
      return;
    }
    const root = scrollRef.current;
    if (!root) {
      return;
    }
    const attempt = (): boolean => {
      const target = [
        ...root.querySelectorAll<HTMLElement>("[data-settings-label]"),
      ].find((el) => el.dataset.settingsLabel === pendingScroll.entry);
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "center" });
        target.classList.add("settings-search-hit");
        window.setTimeout(
          () => target.classList.remove("settings-search-hit"),
          1600,
        );
        onPendingScrollDone();
        return true;
      }
      return false;
    };
    const observer = new MutationObserver(() => {
      if (attempt()) {
        observer.disconnect();
      }
    });
    observer.observe(root, { childList: true, subtree: true });
    const frame = window.requestAnimationFrame(() => {
      if (attempt()) {
        observer.disconnect();
      }
    });
    return () => {
      observer.disconnect();
      window.cancelAnimationFrame(frame);
    };
  }, [pendingScroll, panelTab, scrollRef, onPendingScrollDone]);

  if (panelTab === null || Tab === null) {
    return null;
  }
  return (
    // Only a panel's first view waits, so a promptly arriving panel never flashes the fallback.
    <SettingsPanelBoundary
      tab={panelTab}
      message={t("settings.dialog.panelFailed")}
      reloadLabel={t("settings.dialog.panelReload")}
    >
      <Suspense
        fallback={
          <div className="fade-in fill-mode-both flex flex-1 animate-in items-center justify-center text-muted-foreground text-sm delay-300 duration-150">
            {t("common.loading")}
          </div>
        }
      >
        <PanelCommitted tab={panelTab}>
          <Tab
            searchEntry={
              pendingScroll?.tab === panelTab ? pendingScroll.entry : undefined
            }
          />
        </PanelCommitted>
      </Suspense>
    </SettingsPanelBoundary>
  );
});

export function SettingsDialog() {
  const t = useT();
  const isOwner = useIsAccountOwner();
  const stacked = useStackedLayout();
  const hubSource = useHubSource();
  const canUpgradeToFullInstall = useFullInstallUpgrade() !== null;
  const { attach: attachRail, onScroll: onRailScroll, className: railFadeClass } = useScrollFades();
  // The list's own scroll bar width, so the tab pills keep equal side insets with or without one.
  const railRef = useCallback(
    (node: HTMLElement | null) => {
      attachRail(node);
      if (!node) {
        return;
      }
      // Observer only (it fires once on observe): a read mid-commit forces layout.
      const sync = () => {
        const width = `${node.offsetWidth - node.clientWidth}px`;
        if ((node.style.getPropertyValue("--rail-scrollbar") || "0px") !== width) {
          node.style.setProperty("--rail-scrollbar", width);
        }
      };
      const observer = new ResizeObserver(sync);
      observer.observe(node);
      return () => {
        observer.disconnect();
        attachRail(null);
      };
    },
    [attachRail],
  );
  const visibleTabs = useMemo(() => TABS.filter((tab) => settingsTabVisible(tab.id, isOwner)), [isOwner]);
  // A group whose every tab is hidden (a managed account) drops its heading too.
  const navGroups = useMemo(
    () =>
      SETTINGS_NAV_GROUPS.map((group) => ({
        headingKey: group.headingKey,
        tabs: visibleTabs.filter((tab) => group.ids.includes(tab.id)),
      })).filter((group) => group.tabs.length > 0),
    [visibleTabs],
  );
  const open = useSettingsDialogStore((s) => s.open);
  const requestedTab = useSettingsDialogStore((s) => s.activeTab);
  const activeTab = resolveSettingsTab(requestedTab, isOwner);
  const setActiveTab = useSettingsDialogStore((s) => s.setActiveTab);
  const closeDialog = useSettingsDialogStore((s) => s.closeDialog);
  const browsing = useSettingsDialogStore((s) => s.browsing);
  const browseTabs = useSettingsDialogStore((s) => s.browseTabs);
  const listShown = !stacked || browsing;
  const panelShown = !stacked || !browsing;
  const backRef = useRef<HTMLButtonElement | null>(null);
  // A window that narrows (a turned phone) keeps its open panel.
  useEffect(() => {
    if (open && browsing && !stacked) {
      setActiveTab(activeTab);
    }
  }, [open, browsing, stacked, activeTab, setActiveTab]);
  const opener = useSettingsDialogStore((s) => s.opener);
  const openerFallback = useSettingsDialogStore((s) => s.openerFallback);
  const reduced = useReducedMotion();
  const [query, setQuery] = useState("");

  // Mouse back/forward walks the settings tabs when the active panel has no
  // deeper subpage history of its own (VoiceTab handles its own with capture).
  const tabHistoryRef = useRef<SettingsTab[]>([]);
  const tabFutureRef = useRef<SettingsTab[]>([]);
  const lastTabRef = useRef<SettingsTab>(activeTab);
  const suppressTabHistoryRef = useRef(false);
  useEffect(() => {
    if (lastTabRef.current === activeTab) return;
    if (suppressTabHistoryRef.current) {
      suppressTabHistoryRef.current = false;
      lastTabRef.current = activeTab;
      return;
    }
    tabHistoryRef.current.push(lastTabRef.current);
    tabFutureRef.current = [];
    lastTabRef.current = activeTab;
  }, [activeTab]);
  useEffect(() => {
    if (!open) {
      tabHistoryRef.current = [];
      tabFutureRef.current = [];
      lastTabRef.current = activeTab;
      return;
    }
    const isHistoryButton = (event: MouseEvent) =>
      event.button === 3 || event.button === 4;
    const onMouseDown = (event: MouseEvent) => {
      if (!isHistoryButton(event)) return;
      // The settings modal owns these buttons while it is open. Stop the
      // event here so the chat page behind it never runs its own history
      // navigation as well.
      event.preventDefault();
      event.stopImmediatePropagation();
      const direction = event.button === 3 ? "back" : "forward";
      const detail: { direction: "back" | "forward"; handled: boolean } = {
        direction,
        handled: false,
      };
      window.dispatchEvent(new CustomEvent("settings-history", { detail }));
      if (detail.handled) return;
      if (direction === "back") {
        const previous = tabHistoryRef.current.pop();
        if (!previous) return;
        suppressTabHistoryRef.current = true;
        tabFutureRef.current.push(activeTab);
        setActiveTab(previous);
        return;
      }
      const next = tabFutureRef.current.pop();
      if (!next) return;
      suppressTabHistoryRef.current = true;
      tabHistoryRef.current.push(activeTab);
      setActiveTab(next);
    };
    // Chromium can still turn the release or the follow-up auxclick into
    // history navigation after a prevented mousedown. Swallow every phase
    // while the dialog owns the buttons.
    const swallowHistoryButton = (event: MouseEvent) => {
      if (!isHistoryButton(event)) return;
      event.preventDefault();
      event.stopImmediatePropagation();
    };
    window.addEventListener("mousedown", onMouseDown, true);
    window.addEventListener("mouseup", swallowHistoryButton, true);
    window.addEventListener("auxclick", swallowHistoryButton, true);
    return () => {
      window.removeEventListener("mousedown", onMouseDown, true);
      window.removeEventListener("mouseup", swallowHistoryButton, true);
      window.removeEventListener("auxclick", swallowHistoryButton, true);
    };
  }, [open, activeTab, setActiveTab]);
  // On idle after startup: prefetch the opening tab and the shortcuts list.
  useEffect(() => {
    let cancelIdle: (() => void) | undefined;
    const timer = window.setTimeout(() => {
      cancelIdle = scheduleIdleTask(() => {
        prefetchTab(resolveSettingsTab(useSettingsDialogStore.getState().activeTab, isOwner));
        prefetchTab("keyboard-shortcuts");
      }, 2000);
    }, STARTUP_PREFETCH_DELAY_MS);
    return () => {
      window.clearTimeout(timer);
      cancelIdle?.();
    };
  }, [isOwner]);

  // Prefetch other panels on idle once opened; nothing runs while closed.
  useEffect(() => {
    if (!open || tabsLeftToPrefetch.length === 0) {
      return;
    }
    let cancel: (() => void) | undefined;
    const next = () => {
      // Panels already loaded or loading cost no slot.
      for (let id = tabsLeftToPrefetch.shift(); id; id = tabsLeftToPrefetch.shift()) {
        if (prefetchTab(id)) {
          break;
        }
      }
      if (tabsLeftToPrefetch.length > 0) {
        cancel = scheduleIdleTask(next);
      }
    };
    cancel = scheduleIdleTask(next);
    return () => cancel?.();
  }, [open]);

  const searching = query.trim() !== "";
  const searchTabs = useMemo(
    () =>
      searching
        ? visibleTabs.map((tab) => {
            const tabLabel = t(tab.labelKey);
            return {
              tab,
              tabLabel,
              tabHaystack: foldSearchText(tabLabel),
              rows: settingsSearchRows(
                renderedSearchEntries(
                  SETTINGS_SEARCH_INDEX,
                  tab.id,
                  hubSource,
                  isOwner,
                  canUpgradeToFullInstall,
                ),
                tab.id,
                t,
              ),
            };
          })
        : null,
    [searching, t, visibleTabs, hubSource, isOwner, canUpgradeToFullInstall],
  );

  const results = useMemo(() => {
    const tokens = searchTerms(query);
    if (!searchTabs || tokens.length === 0) {
      return null;
    }
    return searchTabs
      .map(({ tab, tabLabel, tabHaystack, rows }) => {
        const entries = new Set<string>();
        for (const row of rows) {
          if (searchRowMatches(row, tabHaystack, tokens)) {
            entries.add(row.label);
          }
        }
        return {
          tab,
          tabLabel,
          entries: [...entries],
          tabMatches: searchTabMatches(tabHaystack, tokens),
        };
      })
      .filter((r) => r.tabMatches || r.entries.length > 0);
  }, [query, searchTabs]);

  const [pendingScroll, setPendingScroll] = useState<PendingScroll | null>(null);
  const clearPendingScroll = useCallback(() => setPendingScroll(null), []);
  // Last result opened; the query stays so the list can be reused.
  const [openedResult, setOpenedResult] = useState<{
    tab: SettingsTab;
    entry?: string;
  } | null>(null);
  const mainScrollRef = useRef<HTMLDivElement | null>(null);

  const openResult = (tab: SettingsTab, entry?: string) => {
    setActiveTab(tab);
    setOpenedResult({ tab, entry });
    setPendingScroll(entry ? { tab, entry } : null);
  };
  // A panel link can switch tabs, so mark the opened row only while its tab is shown.
  const currentResult = openedResult?.tab === activeTab ? openedResult : null;
  const clearSearch = () => {
    setQuery("");
    setOpenedResult(null);
  };

  useEffect(() => {
    if (open) {
      return;
    }
    const frame = window.requestAnimationFrame(() => {
      setQuery("");
      setOpenedResult(null);
      setPendingScroll(null);
    });
    return () => window.cancelAnimationFrame(frame);
  }, [open]);
  const tabButtonRefs = useRef<Record<SettingsTab, HTMLButtonElement | null>>({
    accounts: null,
    general: null,
    profile: null,
    appearance: null,
    resources: null,
    chat: null,
    characters: null,
    assistants: null,
    personalization: null,
    sandbox: null,
    browser: null,
    "computer-use": null,
    voice: null,
    connections: null,
    connectors: null,
    "keyboard-shortcuts": null,
    library: null,
    data: null,
    "import-export": null,
    knowledge: null,
    "api-keys": null,
    "remote-lan": null,
    agents: null,
    debugging: null,
    about: null,
  });

  const focusTabButton = useCallback((tab: SettingsTab): boolean => {
    const button = tabButtonRefs.current[tab];
    if (!button) {
      return false;
    }
    button.focus({ preventScroll: true });
    if (document.activeElement !== button) {
      return false;
    }
    // "nearest" moves only the list, never the panel beside it.
    button.scrollIntoView({ block: "nearest", inline: "nearest" });
    return true;
  }, []);

  // Tab changes while open (a search result, a deep link): focus follows the active tab.
  useEffect(() => {
    if (!open) {
      return;
    }
    const frame = window.requestAnimationFrame(() => {
      if (!listShown) {
        backRef.current?.focus({ preventScroll: true });
      } else if (document.activeElement !== tabButtonRefs.current[activeTab]) {
        focusTabButton(activeTab);
      }
    });
    return () => window.cancelAnimationFrame(frame);
  }, [open, activeTab, listShown, focusTabButton]);

  const renderNavTab = (tab: TabDef) => {
    const active = activeTab === tab.id;
    return (
      <button
        key={tab.id}
        // Stable handle for UI tests: the label is translated.
        data-testid={`settings-tab-${tab.id}`}
        ref={(node) => {
          tabButtonRefs.current[tab.id] = node;
        }}
        type="button"
        onClick={() => setActiveTab(tab.id)}
        className={cn(
          "relative flex h-[calc(32px*var(--ui-space-scale,1))] items-center gap-2.5 rounded-full pl-3 pr-2.5 text-ui-14p5 leading-ui-19 tracking-nav font-medium transition-colors",
          // Otherwise the flex item shrinks to its text when the list scrolls.
          "shrink-0",
          "focus-visible:outline-none",
          "group-data-stacked/settings:h-[calc(44px*var(--ui-space-scale,1))] group-data-stacked/settings:gap-3.5 group-data-stacked/settings:text-ui-16",
          active && !stacked
            ? "text-accent-foreground"
            : "text-[#383835] dark:text-foreground hover:bg-accent hover:text-accent-foreground focus-visible:ring-1 focus-visible:ring-ring",
        )}
      >
        {active && !stacked && (
          <motion.span
            layoutId="settings-active-pill"
            className="absolute inset-0 rounded-full bg-accent"
            transition={
              reduced
                ? { duration: 0 }
                : {
                    type: "spring",
                    stiffness: 500,
                    damping: 35,
                    mass: 0.5,
                  }
            }
          />
        )}
        {tab.iconComponent ? (
          <tab.iconComponent className="relative z-10 size-icon" />
        ) : tab.icon ? (
          <HugeiconsIcon
            icon={tab.icon}
            strokeWidth={1.75}
            className="relative z-10 size-icon"
          />
        ) : null}
        <span className="relative z-10 min-w-0 truncate">
          {t(tab.labelKey)}
        </span>
        {tab.badgeKey ? (
          // Visual only, so the tab's accessible name stays its label.
          <span aria-hidden="true" className="relative z-10 ml-auto rounded-full bg-control-accent/10 px-2 py-1 text-ui-10 leading-none font-semibold text-control-accent">
            {t(tab.badgeKey)}
          </span>
        ) : null}
        {stacked && (
          <HugeiconsIcon
            icon={ChevronRightStandardIcon}
            strokeWidth={1.75}
            className={cn("size-4 shrink-0 text-muted-foreground/60", !tab.badgeKey && "ml-auto")}
          />
        )}
      </button>
    );
  };

  return (
    <>
      <Dialog open={open} onOpenChange={(o) => !o && closeDialog()}>
        <DialogContent
          data-settings-dialog
          onEscapeKeyDown={(event) => {
            const input = event.target;
            if (input instanceof HTMLInputElement && input.hasAttribute("data-connector-search") && input.value) {
              event.preventDefault();
            }
            // Escape closes the suggestion popup, not the dialog.
            if (input instanceof HTMLInputElement && input.getAttribute("role") === "combobox" && input.getAttribute("aria-expanded") === "true") {
              event.preventDefault();
            }
          }}
          showCloseButton={false}
          // One focus move: each one restyles the page in WebKit.
          onOpenAutoFocus={(e) => {
            if (focusTabButton(activeTab)) {
              e.preventDefault();
            }
          }}
          overlayClassName="bg-black/40"
          overlayTone="strong"
          onCloseAutoFocus={(e) => {
            // radix loses its previous-focus reference when tab focus runs in requestAnimationFrame.
            const focusTarget = [opener, openerFallback].find(
              (element) =>
                element?.isConnected && !element.closest("[inert], [hidden]"),
            );
            if (focusTarget) {
              e.preventDefault();
              focusTarget.focus({ preventScroll: true });
            }
          }}
          className={cn(
            "settings-surface !max-w-[min(1060px,calc(100vw-2rem))] h-[min(820px,calc(100dvh-var(--studio-window-chrome-top,0px)-2rem))] w-[min(1060px,calc(100vw-2rem))] p-0 overflow-hidden",
            // Soft shadow, no outline ring.
            "shadow-border rounded-3xl ring-0",
            // Same chrome-subtracted height the shared DialogContent uses at this
            // breakpoint: a plain h-dvh wins tailwind-merge and would hang the surface
            // (and its overflow-hidden bottom edge) below the window. 0px on web.
            "max-sm:h-[calc(100dvh-var(--studio-window-chrome-top,0px))] max-sm:w-dvw max-sm:!max-w-none max-sm:rounded-none",
            "3xl:w-[min(1220px,calc(100vw-2rem))] 3xl:!max-w-[min(1220px,calc(100vw-2rem))] 3xl:h-[min(960px,calc(100dvh-var(--studio-window-chrome-top,0px)-2rem))]",
          )}
        >
          <DialogTitle className="sr-only">
            {t("settings.dialog.title")}
          </DialogTitle>
          <DialogDescription className="sr-only">
            {t("settings.dialog.description")}
          </DialogDescription>
          <div
            data-stacked={stacked || undefined}
            className="group/settings relative flex h-full min-h-0 min-w-0 w-full data-stacked:flex-col"
          >
            {/* Match the app shell: tabs on the sidebar fill, content on the
                page fill, so both track the active palette. */}
            <aside
              hidden={!listShown}
              className={cn(
                "font-heading flex w-[min(calc(248px*var(--ui-space-scale,1)),50%)] shrink-0 flex-col border-r border-sidebar-border bg-sidebar text-sidebar-foreground px-2 py-2 dark:border-r-0 group-data-stacked/settings:min-h-0 group-data-stacked/settings:w-full group-data-stacked/settings:flex-1 group-data-stacked/settings:border-r-0",
                !stacked && "md:max-lg:w-[min(calc(208px*var(--ui-space-scale,1)),50%)]",
              )}
            >
              {/* Visual only: the dialog's sr-only DialogTitle already names it. */}
              <p
                aria-hidden={true}
                className="shrink-0 px-3 pt-3 pb-3 text-lg font-semibold text-sidebar-foreground group-data-stacked/settings:pt-2 group-data-stacked/settings:text-xl"
              >
                {t("settings.dialog.title")}
              </p>
              <div className="relative mx-1 mb-3 shrink-0">
                <HugeiconsIcon
                  icon={Search01Icon}
                  strokeWidth={2}
                  className="pointer-events-none absolute top-[calc(50%-0.5px)] left-[calc(13.5px*var(--ui-space-scale,1))] size-4 -translate-y-1/2 text-muted-foreground"
                />
                <input
                  value={query}
                  onChange={(e) => {
                    setQuery(e.target.value);
                    setOpenedResult(null);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Escape" && query) {
                      e.stopPropagation();
                      clearSearch();
                    }
                  }}
                  data-type-to-activate="settings-search"
                  placeholder={t("common.search")}
                  aria-label={t("settings.dialog.searchPlaceholder")}
                  className="h-[calc(36px*var(--ui-space-scale,1))] w-full rounded-full border-0 bg-accent pt-px pr-9 pl-[calc(39.5px*var(--ui-space-scale,1))] text-ui-14p5 text-foreground outline-none transition-colors placeholder:text-muted-foreground dark:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.14*var(--contrast-wash-gain,1)))]"
                />
                {query && (
                  <button
                    type="button"
                    onClick={clearSearch}
                    aria-label={t("settings.dialog.closeAriaLabel")}
                    className="absolute top-1/2 right-[calc(12.5px*var(--ui-space-scale,1))] flex size-4 -translate-y-1/2 items-center justify-center rounded-full text-muted-foreground hover:text-foreground"
                  >
                    <HugeiconsIcon icon={CancelCircleIcon} className="size-4" />
                  </button>
                )}
              </div>
              {results ? (
                <div className="hover-scrollbar flex min-h-0 flex-1 flex-col gap-1 overflow-y-auto p-1 group-data-stacked/settings:[&_button]:h-[calc(40px*var(--ui-space-scale,1))]">
                  {results.length === 0 ? (
                    <p className="px-3 py-2 text-sm text-muted-foreground">
                      {t("settings.dialog.searchNoResults")}
                    </p>
                  ) : (
                    results.map(({ tab, tabLabel, entries }) => (
                      <div key={tab.id} className="flex flex-col">
                        <button
                          type="button"
                          onClick={() => openResult(tab.id)}
                          aria-current={
                            currentResult?.tab === tab.id && !currentResult.entry
                              ? "true"
                              : undefined
                          }
                          className="flex h-[calc(30px*var(--ui-space-scale,1))] items-center gap-2.5 rounded-full pl-3 pr-2.5 text-ui-13p5 font-medium text-muted-foreground transition-colors hover:bg-accent hover:text-accent-foreground aria-[current=true]:bg-accent aria-[current=true]:text-accent-foreground"
                        >
                          {tab.iconComponent ? (
                            <tab.iconComponent className="size-icon shrink-0" />
                          ) : tab.icon ? (
                            <HugeiconsIcon
                              icon={tab.icon}
                              strokeWidth={1.75}
                              className="size-icon shrink-0"
                            />
                          ) : null}
                          <span className="min-w-0 truncate">{tabLabel}</span>
                        </button>
                        {entries.map((entry) => (
                          <button
                            key={entry}
                            type="button"
                            onClick={() => openResult(tab.id, entry)}
                            aria-current={
                              currentResult?.tab === tab.id &&
                              currentResult.entry === entry
                                ? "true"
                                : undefined
                            }
                            className="flex h-[calc(30px*var(--ui-space-scale,1))] items-center rounded-full pl-10 pr-2.5 text-left text-ui-14 text-sidebar-foreground transition-colors hover:bg-accent hover:text-accent-foreground aria-[current=true]:bg-accent aria-[current=true]:text-accent-foreground"
                          >
                            <span className="min-w-0 truncate">{entry}</span>
                          </button>
                        ))}
                      </div>
                    ))
                  )}
                </div>
              ) : null}
              <nav
                ref={railRef}
                onScroll={onRailScroll}
                className={cn(
                  // Scroll bar at the panel edge: right padding gives back --rail-scrollbar, left
                  // widens to match.
                  "hover-scrollbar settings-rail-fade -mx-2 flex min-h-0 flex-1 flex-col gap-0.5 overflow-y-auto py-1 pl-[max(calc(var(--spacing)*3),var(--rail-scrollbar,0px))] pr-[max(0px,calc(var(--spacing)*3-var(--rail-scrollbar,0px)))]",
                  railFadeClass,
                  results !== null && "hidden",
                )}
              >
                {navGroups.map((group, index) => {
                  const headingId = group.headingKey ? `settings-nav-group-${index}` : undefined;
                  return (
                    <div
                      key={group.headingKey ?? `group-${index}`}
                      className="flex flex-col gap-0.5 [&:not(:first-child)]:mt-4"
                    >
                      {headingId && group.headingKey ? (
                        <h3
                          id={headingId}
                          className="px-3 pb-1 text-ui-12 font-medium text-muted-foreground"
                        >
                          {t(group.headingKey)}
                        </h3>
                      ) : null}
                      {/* The heading stays outside the group it names, so screen readers say it once. */}
                      <div
                        // biome-ignore lint/a11y/useSemanticElements: a fieldset brings a default box and min-width.
                        role="group"
                        aria-labelledby={headingId}
                        className="flex flex-col gap-0.5"
                      >
                        {group.tabs.map(renderNavTab)}
                      </div>
                    </div>
                  );
                })}
              </nav>
            </aside>

            <button
              type="button"
              onClick={closeDialog}
              className="absolute top-3 end-3 z-10 flex size-[calc(30px*var(--ui-space-scale,1))] items-center justify-center rounded-full text-[#383835] dark:text-foreground transition-colors hover:bg-accent hover:text-accent-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring group-data-stacked/settings:top-2 group-data-stacked/settings:size-[calc(40px*var(--ui-space-scale,1))]"
              aria-label={t("settings.dialog.closeAriaLabel")}
            >
              <HugeiconsIcon icon={Cancel01Icon} className="size-4 group-data-stacked/settings:size-4.5" />
            </button>

            <main className="relative flex min-h-0 min-w-0 flex-1 flex-col bg-background" hidden={!panelShown}>
              {/* The pane is the page colour, not the dialog's card, so its dropdowns glow in --background. */}
              <DropdownGlowContext.Provider value={null}>
                {stacked && (
                  <div className="flex h-[calc(54px*var(--ui-space-scale,1))] shrink-0 items-center px-2">
                    <button
                      ref={backRef}
                      type="button"
                      onClick={browseTabs}
                      className="flex h-[calc(40px*var(--ui-space-scale,1))] items-center gap-1 rounded-full pr-3.5 pl-2 font-heading text-ui-16 font-medium text-foreground transition-colors hover:bg-accent focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                    >
                      <HugeiconsIcon icon={ChevronLeftStandardIcon} strokeWidth={1.75} className="size-5" />
                      {t("settings.dialog.title")}
                    </button>
                  </div>
                )}
                <div
                  ref={mainScrollRef}
                  data-settings-main-scroll=""
                  // Native bar hidden (index.css); the drawn thumb overlays the edge.
                  className="flex min-h-0 min-w-0 flex-1 flex-col overflow-y-auto px-12 py-6 group-data-stacked/settings:px-5 group-data-stacked/settings:pt-2"
                >
                  <SettingsPanelPane
                    activeTab={activeTab}
                    isOwner={isOwner}
                    pendingScroll={pendingScroll}
                    onPendingScrollDone={clearPendingScroll}
                    scrollRef={mainScrollRef}
                  />
                </div>
                {/* Drawn: a macOS overlay bar insets its thumb and ignores ::-webkit-scrollbar. */}
                <ListScrollbar
                  target={mainScrollRef}
                  flush={true}
                  inset={2}
                  thumbClassName="settings-scroll-thumb"
                />
              </DropdownGlowContext.Provider>
            </main>
          </div>
        </DialogContent>
      </Dialog>
    </>
  );
}
