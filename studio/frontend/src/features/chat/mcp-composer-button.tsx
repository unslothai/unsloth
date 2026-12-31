// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { listChatMcpServers, setMcpEnabledForChat } from "./mcp-chat-selection";
import { mcpServerScope } from "./api/chat-adapter";
import "@/i18n/en/surfaces";
import { useIsAccountOwner } from "@/features/auth";
import { useT } from "@/i18n";
import { usePlatformStore } from "@/config/env";
import {
  PlusItemText,
  PlusMenuSection,
  matchesPlusQuery,
  usePlusNestedSubClass,
} from "@/components/assistant-ui/plus-menu-parts";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { MenuTickIcon } from "@/lib/tick-icon";
import { openExternalLink } from "@/lib/open-link";
import { cn } from "@/lib/utils";
import { Cancel01Icon, McpServerIcon, PlusSignIcon, PowerIcon, Settings01Icon } from "@hugeicons/core-free-icons";
import { ConnectorPlugIcon } from "@/lib/plug-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type Dispatch,
  type ReactNode,
  type SetStateAction,
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import {
  loadSystemOneSettings,
  subscribeSystemOneSettings,
  useSettingsDialogStore,
  useShortcut,
} from "@/features/settings";
import {
  type ConnectorAuthState,
  type ConnectorEntry,
  ConnectorLogo,
  connectorNeedsSignIn,
  hiddenActiveConnectors,
  listConnectorAuthState,
  listConnectorCatalog,
  isRemoteServer,
  menuConnectors,
  menuSuggestedConnectors,
  openAppsPage,
  useConnectorsDeepLink,
  rankMenuConnectors,
} from "@/features/connectors";

import { subscribeToMcpServerMutationSettlements } from "./api/mcp-server-mutation-tracker";
import {
  type McpServerConfig,
  createMcpServer,
} from "./api/mcp-servers-api";
import type { EditorMcpId } from "./api/mcp-servers-api";
import { EditorLogo } from "./editor-preview/editor-logo";
import { StudioMcpToolsDialog } from "@/features/settings/components/studio-mcp-tools-dialog";
import { EDITOR_MCP } from "./editor-mcp-catalog";
import { ManagedAppDialog, type ManagedAppId } from "./managed-app-dialog";
import { MCP_PRESETS, type McpPreset } from "./mcp-presets";
import { mcpSigninName, usePendingMcpSignins } from "./mcp-oauth-signins";
import { normalizeMcpUrl } from "./mcp-server-url";
import { useChatActive } from "./runtime-provider";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { noteConnectorUse, newlyEnabledExamples, noteMcpExamples, usePlusMenuPrefsStore } from "./stores/plus-menu-prefs-store";
import { useEnabledMcpServersStore } from "./stores/enabled-mcp-servers-store";

const MCP_PINNED_PRESET = "unsloth-studio";
const MCP_SUGGESTED_EXAMPLES = ["unsloth-docs", "huggingface", "blender", "unreal"];
const MCP_RECENT_EXAMPLES = 3;
const MCP_MORE_EDITOR_ORDER: readonly EditorMcpId[] = ["godot", "unity", "figma", "roblox", "unreal"];
const MCP_SUGGEST_UNTIL = 1;

const UNSLOTH_APP_DESCRIPTION = "Ask it to load models, make images, train and export";

const PRESET_LOGOS: Partial<Record<string, string>> = {
  "unsloth-studio": "rounded.png",
  "unsloth-docs": "sticker.png",
  context7: "connector-logos/context7.svg",
  huggingface: "hub/profile/logo/hf.svg",
};

// One toast per refusal, not one per reply or per composer.
const warnedRefusals = new Map<string, string>();
let connectorCatalog: Promise<ConnectorEntry[]> | null = null;
const announcedSignins = new Set<string>();

/** `watch` is off for the + panel's copy: one instance refreshing after each reply is enough. */
function McpMoreSubContent({ children }: { children: ReactNode }) {
  const nested = usePlusNestedSubClass();
  return (
    <DropdownMenuSubContent
      className={cn("unsloth-plus-menu mcp-menu", nested)}
    >
      {children}
    </DropdownMenuSubContent>
  );
}

/** Taken when a list expands, so a pick moves no row until the menu closes. */
type HeldApps = Partial<Record<"menu" | "submenu", { recent: readonly string[]; revealed: readonly string[] }>>;

function MoreAppsOn({
  count,
  list,
  open,
  onExpand,
  setHeldApps,
}: {
  count: number;
  list: keyof HeldApps;
  open: boolean;
  onExpand: () => void;
  setHeldApps: Dispatch<SetStateAction<HeldApps>>;
}) {
  const t = useT();
  const handoff = useRef<(() => void) | null>(null);
  useLayoutEffect(() => {
    if (open) handoff.current?.();
  }, [open]);
  useEffect(() => () => setHeldApps((now) => (now[list] ? { ...now, [list]: undefined } : now)), [list, setHeldApps]);
  if (open) return null;
  return (
    <DropdownMenuItem
      aria-expanded={false}
      onSelect={(event) => {
        event.preventDefault();
        const item = event.currentTarget as HTMLElement;
        const before = item.previousElementSibling;
        const keyboard = item.hasAttribute("data-plus-active");
        const focused = item === document.activeElement;
        handoff.current = () => {
          const row = before?.nextElementSibling;
          if (!(row instanceof HTMLElement)) return;
          if (keyboard) row.setAttribute("data-plus-active", "");
          if (focused) row.focus();
        };
        onExpand();
      }}
      className="text-muted-foreground"
    >
      <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={2} />
      {/* Wraps: truncating a long translation would cut off the count. */}
      <span className="min-w-0">{t("settings.connectors.moreAppsOn", { count })}</span>
    </DropdownMenuItem>
  );
}

export function useMcpMenu({
  watch = true,
  openDialog = (open) => open(),
}: { watch?: boolean; openDialog?: (open: () => void) => void } = {}) {
  const closeRef = useRef<() => void>(() => {});
  const t = useT();
  const modelLoaded = useChatRuntimeStore(
    (s) => !!s.params.checkpoint && !s.modelLoading,
  );
  const supportsTools = useChatRuntimeStore((s) => s.supportsTools);
  const paused = usePlatformStore((s) => s.toolCallsPaused);
  const threadId = useChatRuntimeStore((s) => s.activeThreadId);
  const chatEpoch = useChatRuntimeStore((s) => s.mcpChatEpoch);
  const projectId = useChatRuntimeStore((s) => s.activeProjectId);
  const selected = useChatRuntimeStore((s) => s.mcpChatServerIds);
  const projectApps = useChatRuntimeStore((s) => s.projectMcpServerIds);
  const [projectIds, setProjectIds] = useState<string[] | null>(null);
  const assistantIds = mcpServerScope(threadId).mcp_server_ids;
  const mcpEnabledForChat = useChatRuntimeStore((s) => s.mcpEnabledForChat);
  const setToolsEnabled = useChatRuntimeStore((s) => s.setToolsEnabled);

  const [servers, setServers] = useState<McpServerConfig[]>([]);
  const settingsOpen = useSettingsDialogStore((s) => s.open);
  const [managedApp, setManagedApp] = useState<ManagedAppId | null>(null);
  const [studioToolsOpen, setStudioToolsOpen] = useState(false);
  const isOwner = useIsAccountOwner();
  const [serversLoaded, setServersLoaded] = useState(false);
  const [pendingUrls, setPendingUrls] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const pendingUrlsRef = useRef(new Set<string>());
  const [hintKey, setHintKey] = useState<string | null>(null);
  const [decisionsUrl, setDecisionsUrl] = useState<string | null>(null);
  const [checkingAuth, setCheckingAuth] = useState(false);
  const [authState, setAuthState] = useState<Record<string, ConnectorAuthState>>({});
  const [catalog, setCatalog] = useState<ConnectorEntry[]>([]);
  const recentConnectorIds = usePlusMenuPrefsStore((s) => s.recentConnectorIds);
  const [heldApps, setHeldApps] = useState<HeldApps>({});
  const usedMcpExamples = usePlusMenuPrefsStore((s) => s.usedMcpExamples);
  const decisionsRefreshGenerationRef = useRef(0);
  const listRefreshGenerationRef = useRef(0);
  const hasLoadedServerSnapshotRef = useRef(false);

  const usable = !modelLoaded || supportsTools;

  const refresh = useCallback(
    async (waitForPendingMutations = true, minimumMutationEpoch = 0) => {
      const generation = listRefreshGenerationRef.current + 1;
      listRefreshGenerationRef.current = generation;
      const decisionsGeneration = decisionsRefreshGenerationRef.current + 1;
      decisionsRefreshGenerationRef.current = decisionsGeneration;
      setServersLoaded(false);
      loadSystemOneSettings().then(
        (settings) => {
          if (decisionsRefreshGenerationRef.current !== decisionsGeneration)
            return;
          setDecisionsUrl(settings.enabled ? settings.mcpUrl : null);
        },
        () => {
          if (decisionsRefreshGenerationRef.current !== decisionsGeneration)
            return;
          setDecisionsUrl(null);
        },
      );
      try {
        const [rows, project] = await listChatMcpServers(
          threadId, projectId, waitForPendingMutations, minimumMutationEpoch,
        );
        if (listRefreshGenerationRef.current !== generation) return;
        setProjectIds(project?.mcpServerIds ?? null);
        setServers(rows);
        hasLoadedServerSnapshotRef.current = true;
        setServersLoaded(true);
        // Loaded even with no apps added: the menu suggests a few to start with.
        connectorCatalog ??= listConnectorCatalog().catch(() => {
          connectorCatalog = null;
          return [];
        });
        void connectorCatalog.then(setCatalog);
        const needsAuth = rows.some((row) => row.use_oauth);
        setCheckingAuth(needsAuth);
        if (needsAuth) {
          void listConnectorAuthState().catch(() => ({})).then((states) => {
            if (listRefreshGenerationRef.current !== generation) return;
            setAuthState(states);
            setCheckingAuth(false);
          });
        }
        return rows;
      } catch {
        if (
          listRefreshGenerationRef.current === generation &&
          hasLoadedServerSnapshotRef.current
        ) {
          setProjectIds([]);
          setCheckingAuth(false);
          setServersLoaded(true);
        }
      }
    },
    [threadId, projectId, projectApps],
  );

  useEffect(
    () =>
      subscribeSystemOneSettings((settings) => {
        decisionsRefreshGenerationRef.current += 1;
        setDecisionsUrl(settings.enabled ? settings.mcpUrl : null);
      }),
    [],
  );

  const applyServer = useCallback((server: McpServerConfig) => {
    setServers((current) => {
      const index = current.findIndex(
        (candidate) => candidate.id === server.id,
      );
      if (index === -1) return [...current, server];
      return current.map((candidate) =>
        candidate.id === server.id ? server : candidate,
      );
    });
  }, []);

  useEffect(() => {
    const unsubscribe = subscribeToMcpServerMutationSettlements((epoch) => {
      void refresh(false, epoch);
    });
    return () => {
      unsubscribe();
      decisionsRefreshGenerationRef.current += 1;
      listRefreshGenerationRef.current += 1;
    };
  }, [refresh]);

  const replying = useChatRuntimeStore((s) =>
    Object.values(s.runningByThreadId).some(Boolean),
  );
  const repliedRef = useRef(false);
  useEffect(() => {
    if (!watch) return;
    if (replying) {
      repliedRef.current = true;
      return;
    }
    if (!repliedRef.current) return;
    repliedRef.current = false;
    void refresh().then((rows) => {
      for (const server of rows ?? []) {
        const refusal = server.is_enabled ? server.probe_error : null;
        if (!refusal) {
          warnedRefusals.delete(server.id);
        } else if (warnedRefusals.get(server.id) !== refusal) {
          warnedRefusals.set(server.id, refusal);
          toast.warning(`"${server.display_name}" tools are not available`, {
            description: refusal,
          });
        }
      }
    });
  }, [replying, refresh, watch]);

  const signins = usePendingMcpSignins(
    watch &&
      replying &&
      !settingsOpen &&
      servers.some(
        (server) =>
          server.is_enabled && server.use_oauth && server.oauth_flow !== "web",
      ),
  );
  useEffect(() => {
    const waiting = new Set(signins.map((signin) => signin.authorization_url));
    for (const id of announcedSignins) {
      if (!waiting.has(id)) {
        announcedSignins.delete(id);
        toast.dismiss(id);
      }
    }
    for (const signin of signins) {
      if (announcedSignins.has(signin.authorization_url)) continue;
      announcedSignins.add(signin.authorization_url);
      toast(`Sign in to "${mcpSigninName(signin, servers)}"`, {
        id: signin.authorization_url,
        description: "Its tools are waiting for this sign-in.",
        duration: Infinity,
        action: {
          label: "Sign in",
          onClick: () => {
            openExternalLink(signin.authorization_url);
            openAppsPage();
          },
        },
      });
    }
  }, [signins, servers]);

  useEffect(() => {
    if (!watch || settingsOpen) return;
    let cancelled = false;
    queueMicrotask(() => {
      if (!cancelled) void refresh();
    });
    return () => {
      cancelled = true;
    };
  }, [refresh, settingsOpen, watch]);

  useEffect(() => {
    if (!settingsOpen) useConnectorsDeepLink.setState({ chatEpoch: null });
  }, [settingsOpen]);

  const presets: readonly McpPreset[] = decisionsUrl
    ? [
        ...MCP_PRESETS,
        {
          id: "unsloth-decisions",
          displayName: "Unsloth Decisions",
          url: decisionsUrl,
        },
      ]
    : MCP_PRESETS;
  const available = (id: string) =>
    (!projectIds || projectIds.includes(id)) && (!assistantIds || assistantIds.includes(id));
  const checked = (server: McpServerConfig) => server.is_enabled && available(server.id) &&
    mcpEnabledForChat && (!selected || selected.includes(server.id));
  const enabledUrls = new Set(
    servers.filter(checked).map((s) => normalizeMcpUrl(s.url)),
  );
  const customServers = servers.filter(
    (s) =>
      !s.builtin_id &&
      normalizeMcpUrl(s.url) !== "studio:decisions" &&
      normalizeMcpUrl(s.url) !== "studio:tools" &&
      !presets.some((p) => normalizeMcpUrl(p.url) === normalizeMcpUrl(s.url)),
  );
  const blenderEnabled = servers.some(
    (server) => server.builtin_id === "blender" && checked(server),
  );
  const enabledServers = servers.filter(
    (s) =>
      checked(s) &&
      !s.all_chat_tools_off &&
      !connectorNeedsSignIn(s, authState[s.id]) &&
      (decisionsUrl !== null || normalizeMcpUrl(s.url) !== "studio:decisions"),
  );
  const enabledCount = enabledServers.length;
  const enabledNames = enabledServers.map((s) => s.display_name || s.url).join("\u0000");
  const active = usable && !paused && mcpEnabledForChat && enabledCount > 0;

  useEffect(() => {
    if (serversLoaded) {
      useEnabledMcpServersStore.setState({
        count: enabledCount,
        names: enabledNames ? enabledNames.split("\u0000") : [],
      });
    }
  }, [serversLoaded, enabledCount, enabledNames]);

  function renderEditorRow(id: EditorMcpId) {
    const enabled = editorEnabled(id);
    return (
      <DropdownMenuItem
        key={id}
        onSelect={() => {
          closeRef.current();
          openDialog(() => setManagedApp(id));
        }}
        className={enabled ? "relative text-primary font-medium" : "relative"}
      >
        <EditorLogo editor={id} />
        <span className="truncate">{EDITOR_MCP[id].name}</span>
        {enabled ? (
          <HugeiconsIcon
            icon={MenuTickIcon}
            strokeWidth={2}
            className="ml-auto"
          />
        ) : null}
      </DropdownMenuItem>
    );
  }

  function selectServer(target: McpServerConfig, enabled: boolean) {
    if (!available(target.id) || !target.is_enabled) return false;
    const store = useChatRuntimeStore.getState();
    if (store.mcpChatEpoch !== chatEpoch || store.activeProjectId !== projectId) return false;
    if (enabled) {
      return store.includeMcpServer(target.id);
    } else {
      const ids = store.mcpChatServerIds ?? servers.filter(checked).map((server) => server.id);
      store.selectMcpServers(ids.filter((id) => id !== target.id));
    }
    return true;
  }

  async function toggleServer(args: {
    url: string;
    displayName: string;
    checked: boolean;
    existing?: McpServerConfig;
    disablesWebSearch?: boolean;
  }) {
    const norm = normalizeMcpUrl(args.url);
    if (pendingUrlsRef.current.has(norm)) return;
    pendingUrlsRef.current.add(norm);
    setPendingUrls(new Set(pendingUrlsRef.current));
    try {
      let target = args.existing;
      if (!target) {
        target = await createMcpServer({ displayName: args.displayName, url: args.url, isEnabled: true });
        applyServer(target);
      }
      if (selectServer(target, args.checked) && args.checked && args.disablesWebSearch) setToolsEnabled(false);
    } catch (err) {
      toast.error("Failed to update MCP server", {
        description: err instanceof Error ? err.message : String(err),
      });
    } finally {
      pendingUrlsRef.current.delete(norm);
      setPendingUrls(new Set(pendingUrlsRef.current));
    }
  }

  function openConnectors(serverId?: string, signIn = false) {
    closeRef.current();
    openAppsPage(serverId ? { serverId, signIn, chatEpoch } : { add: true, chatEpoch });
  }

  function openConnectorEntry(entryId: string) {
    closeRef.current();
    openAppsPage({ entryId, chatEpoch });
  }

  const renderRow = (opts: {
    key: string;
    label: string;
    url: string;
    displayName: string;
    enabled: boolean;
    existing?: McpServerConfig;
    hint?: string;
    disablesWebSearch?: boolean;
    icon?: ReactNode;
    description?: string;
    trailing?: ReactNode;
  }) => {
    const excluded = opts.existing ? !available(opts.existing.id) : !!(projectIds || assistantIds);
    const unknown = opts.existing?.use_oauth && !authState[opts.existing.id];
    const waiting = unknown && checkingAuth;
    const toolsOff = opts.existing?.all_chat_tools_off;
    const signIn = opts.existing && connectorNeedsSignIn(opts.existing, authState[opts.existing.id]);
    return (
    <DropdownMenuItem
      key={opts.key}
      disabled={excluded || waiting || !serversLoaded || pendingUrls.has(normalizeMcpUrl(opts.url))}
      data-mcp-row={opts.existing?.id ?? opts.key}
      onSelect={(e) => {
        e.preventDefault();
        if (opts.existing) noteConnectorUse(opts.existing.id);
        const needsSetup = !opts.enabled && (signIn || toolsOff);
        if (opts.existing && (unknown || !opts.existing.is_enabled || needsSetup)) {
          openConnectors(opts.existing.id, Boolean(opts.existing.is_enabled && signIn));
          return;
        }
        void toggleServer({
          url: opts.url,
          displayName: opts.displayName,
          checked: !opts.enabled,
          existing: opts.existing,
          disablesWebSearch: opts.disablesWebSearch,
        });
      }}
      onPointerEnter={opts.hint ? () => setHintKey(opts.key) : undefined}
      onPointerLeave={
        opts.hint
          ? () => setHintKey((k) => (k === opts.key ? null : k))
          : undefined
      }
      className={
        opts.enabled && !toolsOff ? "relative text-primary font-medium" : "relative"
      }
    >
      {opts.icon}
      {opts.description ? (
        <PlusItemText label={opts.label} description={opts.description} />
      ) : (
        <span className="truncate">{opts.label}</span>
      )}
      {excluded || unknown || (opts.existing && !opts.existing.is_enabled) ? (
        <span className="ml-auto text-xs text-muted-foreground">
          {excluded ? "Outside this chat" : waiting ? t("common.loading") : unknown ? t("desktopStartup.retry") : t("settings.mcp.status.off")}
        </span>
      ) : signIn ? (
        <span className="ml-auto flex shrink-0 items-center gap-2 text-xs text-muted-foreground">
          {opts.enabled ? t("settings.connectors.signedOut") : t("settings.connectors.signIn")}
          {opts.enabled && <HugeiconsIcon icon={MenuTickIcon} strokeWidth={2} />}
        </span>
      ) : toolsOff ? (
        <span className="ml-auto text-xs text-muted-foreground">
          {t("settings.mcp.tools.title")} · {t("settings.mcp.status.off")}
        </span>
      ) : opts.enabled ? (
        <span className="ml-auto flex shrink-0 items-center gap-2 text-xs font-normal text-destructive">
          {opts.existing?.probe_error ? t("skills.notWorking") : null}
          <HugeiconsIcon icon={MenuTickIcon} strokeWidth={2} className="text-primary" />
        </span>
      ) : null}
      {opts.trailing}
      {opts.hint ? (
        <Tooltip
          open={hintKey === opts.key}
          onOpenChange={(open) => {
            if (!open) setHintKey(null);
          }}
        >
          <TooltipTrigger asChild={true}>
            <span
              aria-hidden={true}
              className="pointer-events-none absolute inset-y-0 right-0 w-0"
            />
          </TooltipTrigger>
          <TooltipContent side="right">{opts.hint}</TooltipContent>
        </Tooltip>
      ) : null}
    </DropdownMenuItem>
    );
  };

  const editorIds = Object.keys(EDITOR_MCP) as EditorMcpId[];
  const editorEnabled = (id: EditorMcpId) =>
    servers.some((server) => server.builtin_id === id && checked(server));
  const localServers = customServers.filter((server) => !isRemoteServer(server));
  const presetOn = (preset: McpPreset) => enabledUrls.has(normalizeMcpUrl(preset.url));
  // Unsloth always stays; the suggestions give way to More once another server is on.
  const otherServersOn =
    presets.filter((preset) => preset.id !== MCP_PINNED_PRESET && presetOn(preset)).length +
    (blenderEnabled ? 1 : 0) +
    editorIds.filter(editorEnabled).length +
    localServers.filter(checked).length;
  const suggesting = otherServersOn < MCP_SUGGEST_UNTIL;
  const exampleIds = [...presets.map((preset) => preset.id), "blender", ...editorIds];
  const exampleOn = (id: string) => {
    const preset = presets.find((entry) => entry.id === id);
    if (preset) return presetOn(preset);
    return id === "blender" ? blenderEnabled : editorEnabled(id as EditorMcpId);
  };
  // Most recently used first; older ones drop back into More as newer ones are used.
  const recentExamples = usedMcpExamples
    .filter((id) => exampleIds.includes(id) && id !== MCP_PINNED_PRESET && !exampleOn(id))
    .slice(0, MCP_RECENT_EXAMPLES);
  const suggestedExamples = suggesting
    ? MCP_SUGGESTED_EXAMPLES.filter((id) => exampleIds.includes(id) && !exampleOn(id) && !recentExamples.includes(id))
    : [];
  const examplesOn = exampleIds.filter((id) => id !== MCP_PINNED_PRESET && exampleOn(id));
  const mainExamples = [MCP_PINNED_PRESET, ...examplesOn, ...recentExamples, ...suggestedExamples].filter((id) =>
    exampleIds.includes(id),
  );
  const moreExamples = [...presets.map((preset) => preset.id), "blender", ...MCP_MORE_EDITOR_ORDER].filter(
    (id) => exampleIds.includes(id) && !mainExamples.includes(id),
  );
  const examplesOnKey = examplesOn.join(",");
  const examplesOnSeen = useRef<string[] | null>(null);
  useEffect(() => {
    if (!serversLoaded) return;
    const now = examplesOnKey ? examplesOnKey.split(",") : [];
    const before = examplesOnSeen.current;
    examplesOnSeen.current = now;
    const added = newlyEnabledExamples(before, now, usePlusMenuPrefsStore.getState().usedMcpExamples);
    if (added.length > 0) noteMcpExamples(added);
  }, [examplesOnKey, serversLoaded]);
  const renderPresetRow = (preset: McpPreset, inApps?: { key: string; description: string }) => {
    const norm = normalizeMcpUrl(preset.url);
    return renderRow({
      key: inApps?.key ?? preset.id,
      description: inApps?.description,
      label: preset.label ?? preset.displayName,
      url: preset.url,
      displayName: preset.displayName,
      enabled: enabledUrls.has(norm),
      existing: servers.find((s) => normalizeMcpUrl(s.url) === norm),
      hint: preset.hint,
      disablesWebSearch: preset.disablesWebSearch,
      trailing:
        preset.id === MCP_PINNED_PRESET && isOwner ? (
          <Tooltip>
            <TooltipTrigger asChild={true}>
              <button
                type="button"
                aria-label={t("settings.mcp.tools.title")}
                data-plain-action=""
                onPointerDown={(e) => e.stopPropagation()}
                onPointerUp={(e) => e.stopPropagation()}
                onKeyDown={(e) => e.stopPropagation()}
                onClick={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  closeRef.current();
                  openDialog(() => setStudioToolsOpen(true));
                }}
                // Translucent, so it reads over the row highlight and glass.
                className={cn(
                  "-my-1 -mr-1.5 flex size-6 shrink-0 items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-[rgb(0_0_0_/_calc(0.08*var(--contrast-wash-gain,1)))] hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring dark:hover:bg-[rgb(255_255_255_/_calc(0.12*var(--contrast-wash-gain,1)))]",
                  !presetOn(preset) && "ml-auto",
                )}
              >
                <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} />
              </button>
            </TooltipTrigger>
            <TooltipContent side="right" className="tooltip-compact">
              {t("settings.mcp.tools.title")}
            </TooltipContent>
          </Tooltip>
        ) : undefined,
      icon: PRESET_LOGOS[preset.id] ? (
        <img
          src={`${import.meta.env.BASE_URL}${PRESET_LOGOS[preset.id]}`}
          alt=""
          className={cn(
            inApps ? "size-[calc(16px*var(--ui-space-scale,1))]" : "size-(--icon-size)",
            "shrink-0",
            preset.id === MCP_PINNED_PRESET && "rounded-[35%]",
          )}
        />
      ) : undefined,
    });
  };
  const renderBlenderRow = () => (
    <DropdownMenuItem
      key="blender"
      onSelect={() => {
        closeRef.current();
        openDialog(() => setManagedApp("blender"));
      }}
      className={blenderEnabled ? "relative text-primary font-medium" : "relative"}
    >
      <EditorLogo editor="blender" />
      <span className="truncate">Blender</span>
      {blenderEnabled ? <HugeiconsIcon icon={MenuTickIcon} strokeWidth={2} className="ml-auto" /> : null}
    </DropdownMenuItem>
  );
  const renderExample = (id: string) => {
    const preset = presets.find((entry) => entry.id === id);
    if (preset) return renderPresetRow(preset);
    return id === "blender" ? renderBlenderRow() : renderEditorRow(id as EditorMcpId);
  };

  const renderBody = (onClose: () => void) => {
    closeRef.current = onClose;
    const appRows = renderAppRows("", true);
    return (
      <>
        <DropdownMenuItem onSelect={() => void setMcpEnabledForChat(!mcpEnabledForChat)}>
          <HugeiconsIcon icon={PowerIcon} strokeWidth={2} />
          {mcpEnabledForChat ? "Turn off MCP" : "Turn on MCP"}
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuLabel>MCP Servers</DropdownMenuLabel>
        {usable && paused ? (
          <DropdownMenuLabel className="text-muted-foreground text-xs font-normal">
            {t("settings.remoteLan.toolsPaused")}
          </DropdownMenuLabel>
        ) : null}
        {usable ? null : (
          <DropdownMenuLabel className="text-muted-foreground text-xs font-normal">
            The loaded model cannot use MCP tools
          </DropdownMenuLabel>
        )}
        {mainExamples.map(renderExample)}
        {localServers.map((server) =>
          renderRow({
            key: server.id,
            label: server.display_name,
            url: server.url,
            displayName: server.display_name,
            enabled: checked(server),
            existing: server,
            hint: server.probe_error ?? undefined,
            icon: (
              <ConnectorLogo
                name={server.display_name}
                serverId={server.id}
                className="size-[calc(16px*var(--ui-space-scale,1))]"
              />
            ),
          }),
        )}
        <DropdownMenuSub>
          <DropdownMenuSubTrigger>More</DropdownMenuSubTrigger>
          <McpMoreSubContent>
            {moreExamples.map(renderExample)}
          </McpMoreSubContent>
        </DropdownMenuSub>
        {appRows.length > 0 ? (
          <>
            <DropdownMenuSeparator />
            <DropdownMenuLabel>{t("settings.chat.menu.connectedApps")}</DropdownMenuLabel>
            {appRows}
          </>
        ) : null}
        <DropdownMenuSeparator />
        <DropdownMenuItem
          onSelect={() => {
            closeRef.current();
            openAppsPage({ tab: "apps", chatEpoch });
          }}
          data-mcp-connectors=""
        >
          <HugeiconsIcon icon={ConnectorPlugIcon} strokeWidth={2} />
          {t("settings.connectors.manageConnectedApps")}
        </DropdownMenuItem>
        <DropdownMenuItem
          onSelect={() => {
            closeRef.current();
            openAppsPage({ tab: "servers", chatEpoch });
          }}
        >
          <HugeiconsIcon icon={McpServerIcon} strokeWidth={2} />
          {t("settings.connectors.manageMcpServers")}
        </DropdownMenuItem>
      </>
    );
  };
  function renderAppRows(query: string, compact = false) {
    const all = menuConnectors(servers, catalog, query);
    const list = compact ? "submenu" : "menu";
    const held = heldApps[list];
    const shown = rankMenuConnectors(all, held?.recent ?? recentConnectorIds, query);
    const hidden = hiddenActiveConnectors(
      all,
      shown,
      (server) => checked(server) && !server.all_chat_tools_off,
      held?.revealed,
    );
    const renderApp = ({ server, entry, description }: (typeof all)[number]) =>
      renderRow({
        key: server.id,
        label: server.display_name,
        url: server.url,
        displayName: server.display_name,
        enabled: checked(server),
        existing: server,
        hint: server.probe_error ?? undefined,
        icon: (
          <ConnectorLogo
            connectorId={entry?.id}
            name={server.display_name}
            serverId={server.id}
            className="size-[calc(16px*var(--ui-space-scale,1))]"
          />
        ),
        description: compact ? undefined : description,
      });
    const rows = (held ? [...shown, ...hidden] : shown).map(renderApp);
    if (query || (hidden.length === 0 && !held)) return rows;
    return [
      ...rows,
      <MoreAppsOn
        key="apps-more-on"
        count={hidden.length}
        list={list}
        open={!!held}
        onExpand={() =>
          setHeldApps((now) => ({
            ...now,
            [list]: { recent: recentConnectorIds, revealed: hidden.map(({ server }) => server.id) },
          }))
        }
        setHeldApps={setHeldApps}
      />,
    ];
  }

  const renderConnectors = (query: string, onClose: () => void) => {
    closeRef.current = onClose;
    const addLabel = t("chatComposer.addConnectors");
    const add = matchesPlusQuery("addConnectors", query, addLabel);
    const unsloth = presets.find((preset) => preset.id === MCP_PINNED_PRESET);
    // Listed with the apps too: few people know chat can drive Unsloth itself.
    const unslothRow =
      unsloth && matchesPlusQuery("unslothApp", query, `${unsloth.label ?? unsloth.displayName} ${UNSLOTH_APP_DESCRIPTION}`)
        ? renderPresetRow(unsloth, { key: "apps-unsloth-studio", description: UNSLOTH_APP_DESCRIPTION })
        : null;
    const appIds = rankMenuConnectors(
      menuConnectors(servers, catalog, query),
      heldApps.menu?.recent ?? recentConnectorIds,
      query,
    ).map(({ entry }) => entry?.id);
    const suggestedEntries = menuSuggestedConnectors(servers, catalog, query);
    const rows = renderAppRows(query);
    const suggested = suggestedEntries.map((entry) => (
      <DropdownMenuItem key={`suggested-${entry.id}`} data-mcp-suggested={entry.id} onSelect={() => openConnectorEntry(entry.id)}>
        <ConnectorLogo connectorId={entry.id} name={entry.name} className="size-[calc(16px*var(--ui-space-scale,1))]" />
        <PlusItemText label={entry.name} description={entry.description.split(". ")[0].replace(/\.$/, "")} />
        <span className="ml-auto shrink-0 text-xs text-muted-foreground">
          {t("settings.connectors.add")}
        </span>
      </DropdownMenuItem>
    ));
    const items = [...rows, ...suggested];
    if (unslothRow) {
      // Right under Gmail, connected or suggested; first when Gmail is not listed.
      const gmail = [...appIds, ...suggestedEntries.map((entry) => entry.id)].indexOf("gmail");
      items.splice(gmail + 1, 0, unslothRow);
    }
    if (items.length === 0 && !add) return null;
    return (
      <>
        {query ? null : <PlusMenuSection>{t("settings.connectors.apps")}</PlusMenuSection>}
        {items}
        {add ? (
          <DropdownMenuItem onSelect={() => openConnectors()}>
            <HugeiconsIcon icon={PlusSignIcon} strokeWidth={2} />
            <PlusItemText label={addLabel} />
          </DropdownMenuItem>
        ) : null}
      </>
    );
  };
  function managedChatToggle(builtin: string, busy: boolean) {
    const server = servers.find((s) => s.builtin_id === builtin && s.is_enabled);
    if (!server) return null;
    const allowed = available(server.id);
    const on = checked(server);
    return (
      <Button
        size="sm"
        variant="outline"
        disabled={!allowed || !serversLoaded || busy}
        onClick={() => selectServer(server, !on)}
      >
        {!allowed ? "Outside this chat" : on ? "Remove from this chat" : "Use in this chat"}
      </Button>
    );
  }

  const dialogs = (
    <>
      {isOwner ? (
        <StudioMcpToolsDialog open={studioToolsOpen} onOpenChange={setStudioToolsOpen} />
      ) : null}
      <ManagedAppDialog app={managedApp} servers={servers} onClose={() => setManagedApp(null)}>
        {managedChatToggle}
      </ManagedAppDialog>
    </>
  );
  return { usable, active, refresh, renderBody, renderConnectors, dialogs };
}

/** Mounts nothing while MCP is off, so such a chat never reads the server list. */
export function McpComposerButton({ side = "bottom" }: { side?: "top" | "bottom" } = {}) {
  const mcpEnabledForChat = useChatRuntimeStore((s) => s.mcpEnabledForChat);
  return mcpEnabledForChat ? <McpPill side={side} /> : null;
}

function McpPill({ side }: { side: "top" | "bottom" }) {
  const { usable, active, refresh, renderBody, dialogs } = useMcpMenu();
  const [menuOpen, setMenuOpen] = useState(false);
  return (
    <>
      <DropdownMenu
        open={menuOpen}
        onOpenChange={(open) => {
          setMenuOpen(open);
          if (open) void refresh();
        }}
      >
        <DropdownMenuTrigger asChild={true}>
          <button
            type="button"
            className={`composer-pill-btn ${usable ? "" : "opacity-40"}`}
            data-pill-label="MCP"
            data-active={active ? "true" : "false"}
            aria-label={usable ? "MCP servers" : "MCP servers, unavailable for the loaded model"}
          >
            <span
              role="button"
              aria-label="Turn off MCP"
              tabIndex={-1}
              onPointerDown={(e) => {
                if (e.currentTarget.closest('[data-pill-compact="true"]')) return;
                e.stopPropagation();
              }}
              onClick={(e) => {
                if (e.currentTarget.closest('[data-pill-compact="true"]')) return;
                e.stopPropagation();
                void setMcpEnabledForChat(false);
              }}
              className="composer-pill-glyph cursor-pointer"
            >
              <HugeiconsIcon
                icon={McpServerIcon}
                className="size-[calc(15px*var(--ui-space-scale,1))]"
                strokeWidth={2}
              />
              <HugeiconsIcon icon={Cancel01Icon} className="composer-pill-x" />
            </span>
            <span>MCP</span>
            <HugeiconsIcon
              icon={ChevronDownStandardIcon}
              strokeWidth={1.5}
              className="composer-pill-caret size-[calc(15px*var(--ui-space-scale,1))]"
            />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          side={side}
          align="start"
          sideOffset={0}
          avoidCollisions={true}
          className="unsloth-plus-menu mcp-menu w-[calc(232px*var(--ui-space-scale,1))]"
        >
          {renderBody(() => setMenuOpen(false))}
        </DropdownMenuContent>
      </DropdownMenu>
      {dialogs}
    </>
  );
}

export function AppsPageShortcut() {
  const chatActive = useChatActive();
  useShortcut("openMcpServers", () => openAppsPage(), { enabled: chatActive });
  return null;
}
