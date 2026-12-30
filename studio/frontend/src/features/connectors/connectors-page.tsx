// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { SETTINGS_PAGE_HEADER } from "@/features/settings/components/settings-page-header";
import "@/i18n/en/surfaces";
import { useT } from "@/i18n";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { Spinner } from "@/components/ui/spinner";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { refreshToolCallsPaused } from "@/config/env";
import {
  RemoteToolsPausedNotice,
  addMcpServersToChat,
  createMcpServer,
  deleteMcpServer,
  listMcpServerTools,
  listMcpServers,
  mcpErrorStatus,
  type McpServerConfig,
  type McpServerToolInfo,
  refreshMcpServerTools,
  broadcastMcpServerChange,
  subscribeToMcpServerMutationSettlements,
  testMcpServer,
  updateMcpServer,
} from "@/features/chat";
import { isTauri } from "@/lib/api-base";
import { AppIcon, ConnectorError, ConnectorLogo, ConnectorSearch, serverLogoId } from "./connector-layout";
import { appIconKey, useProviderIconsStore } from "@/features/chat/stores/provider-icons-store";
import { McpServerIcon, Refresh01Icon, Scroll01Icon, Settings01Icon, Upload01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type Dispatch,
  type ReactNode,
  type SetStateAction,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";
import { UNSLOTH_STUDIO_TOOLS_MCP_URL, normalizeMcpUrl } from "@/features/chat/mcp-server-url";
import {
  type ConnectorAuthState,
  type ConnectorEntry,
  type LocalServer,
  importLocalServer,
  listConnectorAuth,
  listLocalServers,
  listConnectorCatalog,
  signOutConnector,
  replaceGoogleClient,
} from "./api";
import { type ConnectValues, ConnectorConnect } from "./connector-connect";
import { errorText } from "./connect-draft";
import { ConnectorDetail } from "./connector-detail";
import { AppSectionHeading, ConnectorGallery, AddButton, type GalleryTile, TileSection } from "./connector-gallery";
import {
  type ConnectorProbe,
  type ConnectorView as View,
  anotherAccountName,
  attentionFirst,
  connectorForServer,
  connectorEdits,
  connectorStatus,
  isAddedServer,
  isLocalServer,
  matchesConnector,
  probeRequiresSignIn,
  inPopup,
  sameConnectorView,
  setToolsEnabled,
  serverLabel,
  serverTab,
  signInKeyFor,
  tokenHeaders,
} from "./connector-model";
import { ConnectorRow } from "./connector-row";
import { AddDialog, type AddMode } from "./add-dialog";
import { AddMenu } from "./add-menu";
import { PasteField, ServerForm, ServerKindSwitch } from "./server-form";
import { type ServerPick, needsFolder, pickForUrl, serverPicks } from "./server-picks";
import { LocalAppRow } from "./local-app-row";
import { AppIconFrame, UNSLOTH_APP_ID } from "./connector-layout";
import { ManagedAppDialog, type ManagedAppId } from "@/features/chat/managed-app-dialog";
import { EditorLogo } from "@/features/chat/editor-preview/editor-logo";
import { ChatSkillsDialog, type SkillsDialogView, skillKey } from "@/features/chat/components/chat-skills-dialog";
import { SkillsSection } from "@/features/chat/components/skills-section";
import { McpOauthSignins } from "@/features/chat/mcp-oauth-signins";
import {
  type EditorMcpId,
  type McpBuiltinConfig,
  type McpPasteServer,
  type McpPermission,
  clearMcpData,
  listMcpBuiltins,
  updateBlenderMcp,
  updateEditorMcp,
} from "@/features/chat/api/mcp-servers-api";
import { listSkills, useSkillsCatalog } from "@/features/chat/api/skills-api";
import { DIVIDED_ROWS } from "@/lib/divided-rows";
import { cn } from "@/lib/utils";
import { useIsAccountOwner } from "@/features/auth";
import { StudioMcpToolsDialog } from "@/features/settings/components/studio-mcp-tools-dialog";
import { type AppsPageTab, useConnectorsDeepLink } from ".";
import { GoogleWorkspace } from "./google-workspace";
import { connectorCallbackUrl, type SignInResult, useConnectorSignIn } from "./use-connector-sign-in";

const PROBE_TTL_MS = 10 * 60 * 1000;
const probeCache = new Map<string, ConnectorProbe>();

function freshProbes(): Record<string, ConnectorProbe> {
  const now = Date.now();
  const out: Record<string, ConnectorProbe> = {};
  for (const [id, probe] of probeCache) {
    if (now - probe.checkedAt < PROBE_TTL_MS) out[id] = probe;
  }
  return out;
}

function newProbe(ok: boolean, toolCount: number, error: string | null = null, signInRequired?: boolean): ConnectorProbe {
  return { ok, toolCount, error, signInRequired, checkedAt: Date.now() };
}

function canAutoCheck(server: McpServerConfig, authState: Record<string, ConnectorAuthState>): boolean {
  // Checking a local server starts its program, which opening a page must not do.
  return server.is_enabled && !isLocalServer(server) &&
    (!server.use_oauth || (server.oauth_flow === "web" && authState[server.id] === "signed_in"));
}

function setFlag(
  setter: Dispatch<SetStateAction<ReadonlySet<string>>>,
  id: string,
  on: boolean,
) {
  setter((current) => {
    const next = new Set(current);
    if (on) next.add(id);
    else next.delete(id);
    return next;
  });
}

function useConnectorRequests() {
  const requests = useRef(new Map<string, symbol>());
  const [pending, setPending] = useState<ReadonlySet<string>>(() => new Set());

  const clear = useCallback((id: string) => {
    if (requests.current.delete(id)) setFlag(setPending, id, false);
  }, []);

  const begin = useCallback((id: string) => {
    const token = Symbol();
    requests.current.set(id, token);
    setFlag(setPending, id, true);
    return () => requests.current.get(id) === token;
  }, []);

  return { pending, begin, clear };
}

const signsIn = (item: LocalServer) => item.kind === "remote" && item.auth === "oauth";

function LocalConnection({ item, adding, needsClient, onConnect }: {
  item: LocalServer;
  adding: boolean;
  needsClient: boolean;
  onConnect: (clientId?: string, secret?: string) => void;
}) {
  const t = useT();
  const [confirming, setConfirming] = useState(false);
  const [manual, setManual] = useState(false);
  const required = needsClient || Boolean(item.needs_secret);
  const oauth = signsIn(item);
  const showClient = oauth && (required || manual);
  const [id, setId] = useState(item.client_id ?? "");
  const [secret, setSecret] = useState("");
  return (
    <form
      data-connector-local={item.name}
      className="flex min-w-0 flex-wrap items-center gap-x-4 gap-y-3 px-3 py-[calc(15px*var(--ui-space-scale,1))]"
      onSubmit={(event) => {
        event.preventDefault();
        if (item.replacement) {
          setConfirming(true);
          return;
        }
        if (oauth) onConnect(id.trim() || undefined, secret || undefined);
        else onConnect();
        setSecret("");
      }}
    >
      <AppIcon connectorId={item.connector_id} name={item.name} />
      <div className="flex min-w-0 flex-1 flex-col gap-[calc(2px*var(--ui-space-scale,1))]">
        <span className="truncate text-ui-15 leading-ui-20 font-medium">
          {item.name}{item.provider_name && item.provider_name !== item.name && " · " + item.provider_name}
        </span>
        <span className="truncate text-xs leading-ui-20 text-muted-foreground">
          {item.app} · {item.kind === "command" ? t("settings.connectors.runsHere", { program: item.target }) : item.target}
        </span>
        {!item.replacement && (item.project || item.disabled) && (
          <span className="text-xs">
            {item.project ? "Project " + item.project : "Disabled in " + item.app} · Off in chat until enabled
          </span>
        )}
      </div>
      {oauth && !required && (
        <Button
          type="button" size="icon-sm" variant="ghost" disabled={adding}
          className="text-muted-foreground" aria-expanded={manual}
          aria-label={`${t("settings.connectors.manualClient")} · ${item.name}`}
          title={t("settings.connectors.manualClient")}
          onClick={() => setManual((open) => !open)}
        >
          <HugeiconsIcon icon={Settings01Icon} />
        </Button>
      )}
      <Button type="submit" size="sm" variant="outline" className="h-8 px-3 text-xs" disabled={adding}>
        {adding && <Spinner className="size-3.5" />}
        {item.replacement ? "Replace token" : oauth
          ? t("settings.connectors.signIn") : t("settings.connectors.connect")}
      </Button>
      {item.replacement && (
        <AlertDialog open={confirming} onOpenChange={setConfirming}>
          <AlertDialogContent>
            <AlertDialogHeader>
              <AlertDialogTitle>Replace the token for {item.name}?</AlertDialogTitle>
              <AlertDialogDescription>
                Use the token from {item.app} for {item.target}. This may change the account used
                by chats. Existing tool permissions will stay the same.
              </AlertDialogDescription>
            </AlertDialogHeader>
            <AlertDialogFooter>
              <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
              <AlertDialogAction onClick={() => onConnect()}>Replace token</AlertDialogAction>
            </AlertDialogFooter>
          </AlertDialogContent>
        </AlertDialog>
      )}
      {showClient && (
        <div className="w-full text-xs">
          <p className="mb-2">
            {required ? "Create an OAuth app or use an existing client. " : ""}
            {t("settings.connectors.redirect")}
            <code className="block select-all break-all" data-connector-callback>{connectorCallbackUrl()}</code>
          </p>
          <div className="flex flex-wrap gap-2">
            <Input aria-label="Client ID" placeholder="Client ID" autoComplete="off" required={needsClient}
              value={id} onChange={(event) => setId(event.target.value)} />
            <Input aria-label="Client secret" type="password" autoComplete="new-password"
              placeholder={t("settings.connectors.secret")} required={item.needs_secret}
              value={secret} onChange={(event) => setSecret(event.target.value)} />
          </div>
        </div>
      )}
    </form>
  );
}

const BUILTIN_TILES: { id: ManagedAppId; name: string; description: string }[] = [
  { id: "blender", name: "Blender", description: "Model, light and render 3D scenes." },
  { id: "roblox", name: "Roblox Studio", description: "Build places and run Luau." },
  { id: "unreal", name: "Unreal Engine", description: "Edit levels, assets and Blueprints." },
  { id: "unity", name: "Unity", description: "Edit scenes, assets and C# scripts." },
  { id: "godot", name: "Godot", description: "Edit scenes and scripts, then run them." },
  { id: "figma", name: "Figma", description: "Read frames, styles and assets." },
];

export function ConnectorsPage() {
  const t = useT();
  const chatEpoch = useConnectorsDeepLink((state) => state.chatEpoch);
  const [catalog, setCatalog] = useState<ConnectorEntry[]>([]);
  const [query, setQuery] = useState("");
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const returnTo = useRef<{ scroll: number; selector: string } | null>(null);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [servers, setServers] = useState<McpServerConfig[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [authState, setAuthState] = useState<Record<string, ConnectorAuthState>>({});
  const [accounts, setAccounts] = useState<Record<string, string>>({});
  const [localWarnings, setLocalWarnings] = useState<string[]>([]);
  const [local, setLocal] = useState<LocalServer[]>([]);
  const [probes, setProbes] = useState<Record<string, ConnectorProbe>>(freshProbes);
  const { pending: checking, begin: beginCheck, clear: clearCheck } = useConnectorRequests();
  const [busyIds, setBusyIds] = useState<ReadonlySet<string>>(() => new Set());
  const [view, setView] = useState<View>({ kind: "list" });
  const [formView, setFormView] = useState<View | null>(null);
  if (inPopup(view) && formView !== view) setFormView(view);
  const [connectBusy, setConnectBusy] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);
  const [draft, setDraft] = useState<{
    name: string; url: string; clientId: string;
    extras: Pick<ConnectValues, "headers" | "isEnabled" | "disabledTools" | "allowedTools" | "oauthScopes" | "oauthResource">;
  } | null>(null);
  const [pendingDelete, setPendingDelete] = useState<McpServerConfig | null>(null);
  const [pendingClear, setPendingClear] = useState<{ server: McpServerConfig | null } | null>(null);
  const [addMode, setAddMode] = useState<AddMode | null>(null);
  // A ref: state would miss a keystroke just before closing.
  const typed = useRef(false);
  const setTyped = useCallback((next: boolean) => {
    typed.current = next;
  }, []);
  const pasting = useRef(false);
  const setPasting = useCallback((next: boolean) => {
    pasting.current = next;
  }, []);
  const [discarding, setDiscarding] = useState<(() => void) | null>(null);
  const [skillsView, setSkillsView] = useState<SkillsDialogView | null>(null);
  const [managedApp, setManagedApp] = useState<ManagedAppId | null>(null);
  const adding = useConnectorsDeepLink((state) => state.add);
  const [tab, setTab] = useState<AppsPageTab>(() => useConnectorsDeepLink.getState().tab ?? "apps");
  const askedTab = useConnectorsDeepLink((state) => state.tab);
  useEffect(() => {
    if (!adding) return;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the deep link is consumed once
    if (askedTab === "skills") setSkillsView({ kind: "new" });
    else if (askedTab !== "servers") setAddMode("app");
    setView(askedTab === "servers" ? { kind: "connect", entryId: null, local: true } : { kind: "list" });
    useConnectorsDeepLink.setState({ add: false });
  }, [adding, askedTab]);
  useEffect(() => {
    if (!askedTab) return;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the deep link is consumed once
    setTab(askedTab);
    if (!adding) setView({ kind: "list" });
    useConnectorsDeepLink.setState({ tab: null });
  }, [adding, askedTab]);
  const { skills } = useSkillsCatalog();
  useEffect(() => {
    void listSkills().catch(() => undefined);
  }, []);
  const [tools, setTools] = useState<Record<string, McpServerToolInfo[] | null>>({});
  const { pending: toolsLoading, begin: beginListing, clear: clearListing } = useConnectorRequests();
  const newServers = useRef(new Map<string, string>());
  const signInViews = useRef(new Map<string, View>());
  const autoChecked = useRef(new Set<string>());
  const mounted = useRef(true);
  const topRef = useRef<HTMLDivElement>(null);
  const viewRef = useRef<View>({ kind: "list" });

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);

  const recordProbe = useCallback((serverId: string, probe: ConnectorProbe | null) => {
    if (!mounted.current) return;
    if (probe) probeCache.set(serverId, probe);
    else probeCache.delete(serverId);
    setProbes((current) => {
      const next = { ...current };
      if (probe) next[serverId] = probe;
      else delete next[serverId];
      return next;
    });
  }, []);

  const resetConnection = useCallback((serverId: string) => {
    clearCheck(serverId);
    clearListing(serverId);
    recordProbe(serverId, null);
    setTools((current) => {
      const next = { ...current };
      delete next[serverId];
      return next;
    });
  }, [clearCheck, clearListing, recordProbe]);

  const previousRefusals = useRef(new Map<string, string>());
  const revision = useRef(0);
  const reload = useCallback(async (minimumMutationEpoch?: number) => {
    const currentRevision = ++revision.current;
    try {
      const [rows, states] = await Promise.all([
        listMcpServers(
          minimumMutationEpoch === undefined
            ? {}
            : { waitForPendingMutations: false, minimumMutationEpoch },
        ),
        listConnectorAuth().catch(() => null),
      ]);
      if (!mounted.current || revision.current !== currentRevision) return rows;
      const refusals = new Map<string, string>();
      for (const row of rows) {
        if (!row.probe_error) continue;
        refusals.set(row.id, row.probe_error);
        // A focus reload can repeat the refusal that the user is already retrying.
        if (previousRefusals.current.get(row.id) === row.probe_error) continue;
        resetConnection(row.id);
        autoChecked.current.delete(row.id);
      }
      previousRefusals.current = refusals;
      setServers(rows);
      setAuthState(states?.states ?? {});
      setAccounts(states?.accounts ?? {});
      setLoaded(true);
      return rows;
    } catch (error) {
      if (!mounted.current) return;
      setLoaded(true);
      toast.error(t("settings.tabs.connectors"), { description: errorText(error) });
    }
  }, [resetConnection, t]);

  const loadCatalog = useCallback(() => {
    setCatalogLoading(true);
    setCatalogError(null);
    listConnectorCatalog()
      .then((entries) => mounted.current && setCatalog(entries))
      .catch((error) => mounted.current && setCatalogError(errorText(error)))
      .finally(() => mounted.current && setCatalogLoading(false));
  }, []);

  const scanRevision = useRef(0);
  const scanning = useRef(false);
  const loadLocal = useCallback(() => {
    const scan = ++scanRevision.current;
    scanning.current = true;
    listLocalServers()
      .then(({ servers, warnings }) => {
        if (!mounted.current || scanRevision.current !== scan) return;
        setLocal((old) => JSON.stringify(old) === JSON.stringify(servers) ? old : servers);
        setLocalWarnings((old) => JSON.stringify(old) === JSON.stringify(warnings) ? old : warnings);
      })
      .catch((error) => {
        if (!mounted.current || scanRevision.current !== scan) return;
        setLocal([]);
        setLocalWarnings([errorText(error)]);
      })
      .finally(() => {
        if (scanRevision.current === scan) scanning.current = false;
      });
  }, []);

  useEffect(() => {
    void refreshToolCallsPaused();
    // eslint-disable-next-line react-hooks/set-state-in-effect -- loads the list on mount
    void reload();
    loadCatalog();
    const unsubscribe = subscribeToMcpServerMutationSettlements((epoch) => {
      void reload(epoch);
      if (viewRef.current.kind === "list") loadLocal();
    });
    const onVisible = () => {
      if (document.visibilityState === "visible") {
        void reload();
        loadLocal();
      }
    };
    window.addEventListener("focus", onVisible);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      unsubscribe();
      window.removeEventListener("focus", onVisible);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [loadCatalog, loadLocal, reload]);

  const listed = useMemo(() => servers.filter(isAddedServer), [servers]);
  const entryFor = (server: McpServerConfig) => connectorForServer(server, catalog);
  const tabOf = (server: McpServerConfig) => serverTab(server, catalog);

  useEffect(() => {
    if (view.kind !== "list") return;
    loadLocal();
    const timer = window.setInterval(() => {
      if (!scanning.current && document.visibilityState === "visible") loadLocal();
    }, 2000);
    return () => window.clearInterval(timer);
  }, [loadLocal, view.kind]);

  const hasOAuth = listed.some((server) => server.use_oauth);
  useEffect(() => {
    if (!hasOAuth) return;
    let stopped = false;
    let pending = false;
    const timer = window.setInterval(async () => {
      if (pending || document.visibilityState !== "visible") return;
      pending = true;
      const start = revision.current;
      try {
        const next = await listConnectorAuth();
        if (stopped || start !== revision.current) return;
        setAuthState((old) => JSON.stringify(old) === JSON.stringify(next.states) ? old : next.states);
        const names = next.accounts ?? {};
        setAccounts((old) => JSON.stringify(old) === JSON.stringify(names) ? old : names);
      } catch {
      } finally {
        pending = false;
      }
    }, 2000);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, [hasOAuth]);

  const loadTools = useCallback(async (serverId: string) => {
    const currentRequest = beginListing(serverId);
    try {
      let list: McpServerToolInfo[];
      try {
        list = await listMcpServerTools(serverId, { permissions: true });
      } catch (error) {
        if (mcpErrorStatus(error) !== 409) throw error;
        const result = await refreshMcpServerTools(serverId);
        if (!result.ok) throw error;
        list = await listMcpServerTools(serverId, { permissions: true });
      }
      if (!mounted.current || !currentRequest()) return;
      setTools((current) => ({ ...current, [serverId]: list }));
      const probe = probeCache.get(serverId);
      if (probe?.ok) {
        recordProbe(serverId, { ...probe, toolCount: list.length, toolNames: list.map((tool) => tool.name) });
      }
    } catch {
      if (!mounted.current || !currentRequest()) return;
      setTools((current) => ({ ...current, [serverId]: null }));
    } finally {
      if (mounted.current && currentRequest()) clearListing(serverId);
    }
  }, [beginListing, clearListing, recordProbe]);

  const previousAccounts = useRef(accounts);
  useEffect(() => {
    const previous = previousAccounts.current;
    previousAccounts.current = accounts;
    for (const id of Object.keys(previous)) {
      if (previous[id] === accounts[id]) continue;
      resetConnection(id);
      if (accounts[id] && viewRef.current.kind === "detail" && viewRef.current.serverId === id) {
        void loadTools(id);
      }
    }
  }, [accounts, loadTools, resetConnection]);

  const check = useCallback(
    async (server: McpServerConfig, { quiet = false } = {}): Promise<boolean | void> => {
      const currentRequest = beginCheck(server.id);
      try {
        const result = await refreshMcpServerTools(server.id);
        if (!mounted.current || !currentRequest()) return;
        const probe = newProbe(result.ok, result.tool_count, result.error, result.sign_in_required);
        probe.discordApp = result.discord_app;
        probe.telegramWebhook = result.telegram_webhook;
        if (result.access_refused) resetConnection(server.id);
        if (server.use_oauth && probeRequiresSignIn(probe)) {
          resetConnection(server.id);
          setAuthState((current) => ({ ...current, [server.id]: "signed_out" }));
          void reload();
        } else {
          recordProbe(server.id, probe);
          if (result.ok) void loadTools(server.id);
          if (!quiet || server.probe_error || result.access_refused) void reload();
        }
        if (!quiet && !result.ok) {
          toast.error(`${server.display_name} · ${t("settings.connectors.failed")}`, {
            description: result.error ?? undefined,
          });
        }
        return result.ok;
      } catch (error) {
        if (!mounted.current || !currentRequest()) return;
        recordProbe(server.id, newProbe(false, 0, errorText(error), false));
        if (!quiet) {
          toast.error(`${server.display_name} · ${t("settings.connectors.failed")}`, { description: errorText(error) });
        }
        return false;
      } finally {
        if (mounted.current && currentRequest()) clearCheck(server.id);
      }
    },
    [beginCheck, clearCheck, loadTools, recordProbe, reload, resetConnection, t],
  );

  const onSignInFinished = useCallback(
    async (result: SignInResult) => {
      const serverId = result.serverId;
      const initialRevision = serverId && newServers.current.get(serverId);
      if (serverId) newServers.current.delete(serverId);
      const origin = signInViews.current.get(result.key);
      signInViews.current.delete(result.key);
      const stillThere = () => Boolean(origin && sameConnectorView(origin, viewRef.current));
      if (result.ok && serverId) {
        broadcastMcpServerChange();
        loadLocal();
        resetConnection(serverId);
        recordProbe(serverId, newProbe(true, result.toolCount ?? 0));
        const rows = await reload();
        const server = rows?.find((row) => row.id === serverId);
        if (!server || !mounted.current) return;
        if (server.is_enabled) void addMcpServersToChat([server.id], chatEpoch);
        toast.success(`${server.display_name} · ${t("settings.connectors.connected")}`);
        void loadTools(serverId);
        if (mounted.current && stillThere()) {
          setConnectError(null);
          if (viewRef.current.kind !== "google") setView({ kind: "detail", serverId });
        }
        return;
      }
      if (initialRevision && serverId) {
        await deleteMcpServer(serverId, initialRevision).catch(() => undefined);
      }
      // After the delete: the list hides servers Studio already has.
      loadLocal();
      if (mounted.current) await reload();
      if (result.cancelled) {
        if (mounted.current && result.key.startsWith("local:")) {
          toast.info("Sign-in cancelled. You can close the provider window.");
        }
        return;
      }
      const shown = viewRef.current.kind !== "list" && !(initialRevision && viewRef.current.kind === "detail");
      if (mounted.current && stillThere() && shown) {
        if (viewRef.current.kind !== "connect") setConnectError(result.error);
      } else if (result.error) toast.error(t("settings.connectors.failed"), { description: result.error });
    },
    [chatEpoch, loadLocal, loadTools, recordProbe, reload, resetConnection, t],
  );

  const signIn = useConnectorSignIn((result) => void onSignInFinished(result));
  const startSignIn = signIn.start;
  const beginSignIn = useCallback(
    (key: string, from: View, options?: Parameters<typeof startSignIn>[1]) => {
      signInViews.current.set(key, from);
      void startSignIn(key, options);
    },
    [startSignIn],
  );

  useEffect(() => {
    if (!loaded) return;
    for (const server of listed) {
      if (server.probe_error || !canAutoCheck(server, authState) || autoChecked.current.has(server.id) || probes[server.id]) continue;
      autoChecked.current.add(server.id);
      void check(server, { quiet: true });
    }
  }, [loaded, listed, authState, probes, check]);

  const deepLink = useConnectorsDeepLink((state) => state.serverId);
  useEffect(() => {
    if (!deepLink || !loaded) return;
    const { serverId, signIn: wantsSignIn } = useConnectorsDeepLink.getState();
    useConnectorsDeepLink.setState({ serverId: null, signIn: false });
    const server = listed.find((row) => row.id === serverId);
    if (!server) return;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the deep link is consumed once
    setView({ kind: "detail", serverId: server.id });
    void loadTools(server.id);
    if (wantsSignIn && server.use_oauth && isTauri) beginSignIn(server.id, { kind: "detail", serverId: server.id });
  }, [deepLink, loaded, listed, loadTools, beginSignIn]);

  useLayoutEffect(() => {
    const from = viewRef.current;
    viewRef.current = view;
    if (inPopup(view) || (inPopup(from) && view.kind === "list")) return;
    const panel = topRef.current?.closest("[data-settings-main-scroll]");
    if (!panel) return;
    const previous = view.kind === "list" ? returnTo.current : null;
    panel.scrollTop = previous?.scroll ?? 0;
    if (previous) {
      const target = topRef.current?.querySelector<HTMLElement>(previous.selector)
        ?? topRef.current?.querySelector<HTMLElement>("[data-connector-search]");
      target?.focus({ preventScroll: true });
      returnTo.current = null;
    } else if (view.kind !== "list") {
      topRef.current?.querySelector<HTMLElement>("header button")?.focus({ preventScroll: true });
    }
  }, [view]);

  async function withBusy(serverId: string, task: () => Promise<void>) {
    setFlag(setBusyIds, serverId, true);
    try {
      await task();
    } catch (error) {
      toast.error(t("desktopStartup.somethingWrong"), { description: errorText(error) });
    } finally {
      if (mounted.current) setFlag(setBusyIds, serverId, false);
    }
  }

  function applyServer(server: McpServerConfig) {
    setServers((current) => current.map((row) => (row.id === server.id ? server : row)));
  }

  const [builtins, setBuiltins] = useState<McpBuiltinConfig[]>([]);
  const [localBusy, setLocalBusy] = useState<string | null>(null);
  const [studioToolsOpen, setStudioToolsOpen] = useState(false);
  const isOwner = useIsAccountOwner();
  const loadBuiltins = useCallback(() => {
    listMcpBuiltins().then(
      (rows) => mounted.current && setBuiltins(rows),
      (error) => console.warn("Couldn't load the built-in apps.", error),
    );
  }, []);
  useEffect(() => {
    loadBuiltins();
    const unsubscribe = subscribeToMcpServerMutationSettlements(() => loadBuiltins());
    const onVisible = () => document.visibilityState === "visible" && loadBuiltins();
    window.addEventListener("focus", onVisible);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      unsubscribe();
      window.removeEventListener("focus", onVisible);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [loadBuiltins]);
  const addingUnsloth = useRef(false);

  async function toggleBuiltin(shown: McpBuiltinConfig, enabled: boolean) {
    setLocalBusy(shown.builtin_id);
    try {
      // Send the saved port and project, not this page's possibly stale copy.
      const app = (await listMcpBuiltins()).find((row) => row.builtin_id === shown.builtin_id) ?? shown;
      const updated = app.builtin_id === "blender"
        ? await updateBlenderMcp({ port: app.port, blender_path: app.blender_path, is_enabled: enabled, consent: false })
        : await updateEditorMcp(app.builtin_id as EditorMcpId, {
          port: app.port || null,
          project_path: app.project_path ?? "",
          is_enabled: enabled,
          consent: false,
        });
      if (updated.is_enabled && updated.server_id) void addMcpServersToChat([updated.server_id], chatEpoch);
      broadcastMcpServerChange();
    } catch (error) {
      toast.error(t("desktopStartup.somethingWrong"), { description: errorText(error) });
    } finally {
      if (mounted.current) setLocalBusy(null);
      loadBuiltins();
    }
  }

  async function toggleUnsloth(server: McpServerConfig, enabled: boolean) {
    setLocalBusy(UNSLOTH_APP_ID);
    try {
      const updated = await updateMcpServer(server.id, { isEnabled: enabled });
      applyServer(updated);
      if (enabled) void addMcpServersToChat([updated.id], chatEpoch);
      broadcastMcpServerChange();
    } catch (error) {
      toast.error(t("desktopStartup.somethingWrong"), { description: errorText(error) });
    } finally {
      if (mounted.current) setLocalBusy(null);
    }
  }

  const unslothUrl = normalizeMcpUrl(UNSLOTH_STUDIO_TOOLS_MCP_URL);
  const unslothServer = servers.find((server) => normalizeMcpUrl(server.url) === unslothUrl);

  async function addUnsloth() {
    if (addingUnsloth.current) return;
    addingUnsloth.current = true;
    try {
      const server = unslothServer
        ? await updateMcpServer(unslothServer.id, { isEnabled: true })
        : await createMcpServer({ displayName: "Unsloth", url: UNSLOTH_STUDIO_TOOLS_MCP_URL, isEnabled: true });
      void addMcpServersToChat([server.id], chatEpoch);
      if (!mounted.current) return;
      if (unslothServer) applyServer(server);
      else addServer(server);
      broadcastMcpServerChange();
      toast.success("Unsloth (this app) is on for chat");
    } catch (error) {
      toast.error(t("desktopStartup.somethingWrong"), { description: errorText(error) });
    } finally {
      addingUnsloth.current = false;
    }
  }

  function addServer(server: McpServerConfig) {
    setServers((current) => current.some((row) => row.id === server.id) ? current : [...current, server]);
  }

  async function saveServer(
    server: McpServerConfig,
    edits: {
      isEnabled?: boolean;
      tools?: McpServerToolInfo[];
      enabled?: boolean;
      permissions?: Record<string, McpPermission>;
      shared?: boolean;
    },
  ) {
    setServers((current) => current.map((row) => row.id !== server.id ? row : {
      ...row,
      is_enabled: edits.isEnabled ?? row.is_enabled,
      tool_permissions: { ...row.tool_permissions, ...edits.permissions },
      shared_with_agents: edits.shared ?? row.shared_with_agents,
      disabled_tools: edits.tools
        ? setToolsEnabled(new Set(row.disabled_tools), edits.tools, Boolean(edits.enabled))
        : row.disabled_tools,
    }));
    await withBusy(server.id, async () => {
      try {
        const names = edits.tools?.map((tool) => tool.name);
        const updated = await updateMcpServer(server.id, {
          isEnabled: edits.isEnabled,
          toolPermissions: edits.permissions,
          sharedWithAgents: edits.shared,
          ...(names ? (edits.enabled ? { enableTools: names } : { disableTools: names }) : {}),
        });
        applyServer(updated);
        if (updated.is_enabled && (edits.isEnabled || (server.all_chat_tools_off && !updated.all_chat_tools_off))) {
          void addMcpServersToChat([updated.id], chatEpoch);
        }
      } catch (error) {
        applyServer(server);
        throw error;
      }
    });
  }

  async function signOut(server: McpServerConfig) {
    await withBusy(server.id, async () => {
      applyServer(await signOutConnector(server.id));
      resetConnection(server.id);
      setAuthState((current) => ({ ...current, [server.id]: "signed_out" }));
      toast.success(`${server.display_name} · ${t("settings.connectors.signedOut")}`);
    });
  }

  async function remove(server: McpServerConfig) {
    await withBusy(server.id, async () => {
      const signInKey = signInKeyFor(signIn.states, server.id);
      if (signIn.states[signInKey]) await signIn.cancel(signInKey);
      await deleteMcpServer(server.id);
      useProviderIconsStore.getState().forget(appIconKey(server.id));
      resetConnection(server.id);
      setServers((current) => current.filter((row) => row.id !== server.id));
      loadLocal();
      if (view.kind === "detail" && view.serverId === server.id) setView(view.fromGoogle ? { kind: "google" } : { kind: "list" });
    });
  }

  async function clearData(server: McpServerConfig | null) {
    try {
      await clearMcpData(server);
      for (const { id } of server ? [server] : servers) {
        resetConnection(id);
        autoChecked.current.delete(id);
      }
      toast.success(t("settings.connectors.dataCleared"));
    } catch (error) {
      toast.error(t("desktopStartup.somethingWrong"), { description: errorText(error) });
    }
  }

  const localKey = (item: LocalServer) => `local:${item.source}:${item.name}:${item.revision}`;

  async function addLocal(item: LocalServer, clientId?: string, secret?: string) {
    const bring = async () => {
      const created = await importLocalServer(item, clientId, secret).catch((error) => {
        loadLocal();
        throw error;
      });
      if (item.replacement) {
        resetConnection(created.id);
        applyServer(created);
      } else {
        addServer(created);
      }
      setLocal((current) => current.filter((row) => localKey(row) !== localKey(item)));
      return created;
    };
    if (signsIn(item)) {
      beginSignIn(localKey(item), { kind: "list" }, {
        connectorId: item.connector_id ?? "custom",
        create: async () => {
          const created = await bring();
          newServers.current.set(created.id, created.updated_at);
          // Like a row's Sign in: the detail view carries the reopen and cancel controls.
          const detail: View = { kind: "detail", serverId: created.id };
          signInViews.current.set(localKey(item), detail);
          if (mounted.current && viewRef.current.kind === "list") setView(detail);
          return created.id;
        },
      });
      return;
    }
    await withBusy(localKey(item), async () => {
      const created = await bring();
      if (created.is_enabled) void addMcpServersToChat([created.id], chatEpoch);
      void check(created);
    });
  }

  function navigate(next: View) {
    setAddMode(null);
    setConnectError(null);
    setView(next);
  }

  function leaveForm(leave: () => void, loses = typed.current) {
    if (loses) setDiscarding(() => leave);
    else leave();
  }

  function setUpByHand() {
    setTab("servers");
    setDraft(null);
    navigate({ kind: "connect", entryId: null, local: true });
  }

  function pickEntry(entry: ConnectorEntry, signInNow = true) {
    if (entry.category === "google") return navigate({ kind: "google" });
    const next: View = { kind: "connect", entryId: entry.id };
    navigate(next);
    if (signInNow && (entry.id === "dropbox" || entry.id === "slack") && !entry.needs_client) {
      void connect(entry, {
        name: entry.name, url: entry.url, auth: "oauth", tokenHeader: "", token: "", clientId: "", clientSecret: "",
      }, null, next);
    }
  }

  const deepEntry = useConnectorsDeepLink((state) => state.entryId);
  useEffect(() => {
    if (!deepEntry || !loaded || catalogLoading) return;
    useConnectorsDeepLink.setState({ entryId: null });
    const entry = catalog.find((row) => row.id === deepEntry);
    // From the + menu: the add page first, never a sign-in window straight away.
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the deep link is consumed once
    if (entry) pickEntry(entry, false);
  });

  function signInTo(draft: McpPasteServer) {
    const next: View = { kind: "connect", entryId: null };
    const extras = {
      headers: draft.headers, isEnabled: !draft.turned_off,
      disabledTools: draft.disabled_tools, allowedTools: draft.allowed_tools,
      oauthScopes: draft.oauth_scopes, oauthResource: draft.oauth_resource,
    };
    setDraft({ name: draft.name, url: draft.url, clientId: draft.client_id ?? "", extras });
    navigate(next);
    void connect(null, {
      name: draft.name, url: draft.url, auth: "oauth", tokenHeader: "", token: "",
      clientId: draft.client_id ?? "", clientSecret: draft.client_secret ?? "", ...extras,
    }, null, next);
  }

  const askedDraft = useConnectorsDeepLink((state) => state.draft);
  useEffect(() => {
    if (!askedDraft || !loaded) return;
    useConnectorsDeepLink.setState({ draft: null });
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the deep link is consumed once
    signInTo(askedDraft);
  });

  function openServer(server: McpServerConfig) {
    setView({ kind: "detail", serverId: server.id, fromGoogle: view.kind === "google" });
    if (tools[server.id] === undefined && (!server.use_oauth || authState[server.id] === "signed_in")) {
      void loadTools(server.id);
    }
  }

  function applyIcon(serverId: string, values: ConnectValues) {
    const icons = useProviderIconsStore.getState();
    if (values.icon !== undefined) icons.setIcon(appIconKey(serverId), values.icon);
    if (values.iconShape) icons.setShape(appIconKey(serverId), values.iconShape);
  }

  async function connect(
    entry: ConnectorEntry | null, values: ConnectValues, editing: McpServerConfig | null, origin = viewRef.current,
  ) {
    setConnectError(null);
    const auth = entry ? entry.auth : values.auth;
    const url = (entry?.url ?? values.url).trim();
    const name = (values.name || entry?.name || "").trim();
    const headers =
      auth === "token" && values.token.trim()
        ? entry
          ? tokenHeaders(entry, values.token)
          : { ...values.headers, [values.tokenHeader.trim() || "Authorization"]: values.token.trim() }
        : values.headers;
    const clientId = values.clientId.trim() || null;
    const clientSecret = values.clientSecret || undefined;

    if (editing) applyIcon(editing.id, values);
    if (editing) {
      const edits = connectorEdits(editing, {
        name, url: entry ? editing.url : url, auth, headers, clientId, clientSecret, catalog: Boolean(entry),
        slackPermissions: values.slackPermissions,
      });
      const save = async () => {
        if (Object.keys(edits).length === 0) return editing;
        if (edits.headers && auth === "token") {
          const result = await testMcpServer({ url: edits.url ?? editing.url, headers: edits.headers });
          if (!result.ok) throw new Error(result.error ?? t("settings.connectors.failed"));
        }
        const updated = await updateMcpServer(editing.id, edits);
        applyServer(updated);
        resetConnection(updated.id);
        return updated;
      };
      const signInChanged = auth === "oauth" && (!editing.use_oauth || url !== editing.url ||
        clientId !== (editing.oauth_client_id ?? null) || Boolean(clientSecret) ||
        edits.slackPermissions !== undefined);
      if (signInChanged) {
        const detail: View = { kind: "detail", serverId: editing.id };
        setView(detail);
        const narrowing = edits.slackPermissions && editing.slack_permissions?.some(
          (permission) => !edits.slackPermissions?.includes(permission),
        );
        if (!narrowing) {
          beginSignIn(editing.id, detail, { connectorId: entry?.id ?? "custom", edits: {
            display_name: edits.displayName, url: edits.url, use_oauth: edits.useOauth,
            oauth_client_id: edits.oauthClientId, oauth_client_secret: edits.oauthClientSecret,
            slack_permissions: edits.slackPermissions,
          } });
        } else {
          beginSignIn(editing.id, detail, { connectorId: entry?.id ?? "custom", create: async () => (await save()).id });
        }
        return;
      }
      setConnectBusy(true);
      try {
        const updated = await save();
        setView({ kind: "detail", serverId: updated.id });
        await reload();
        if (!updated.use_oauth || (updated.is_enabled && updated.oauth_flow === "web")) void check(updated);
      } catch (error) {
        setConnectError(errorText(error));
      } finally {
        if (mounted.current) setConnectBusy(false);
      }
      return;
    }

    const payload = {
      displayName: name,
      pendingSetup: auth === "oauth",
      url,
      useOauth: auth === "oauth",
      oauthFlow: auth === "oauth" ? ("web" as const) : null,
      connectorId: entry?.id ?? null,
      slackPermissions: values.slackPermissions,
      isEnabled: values.isEnabled,
      disabledTools: values.disabledTools,
      allowedTools: values.allowedTools,
      oauthScopes: values.oauthScopes,
      oauthResource: values.oauthResource,
      headers,
      oauthClientId: auth === "oauth" ? clientId : null,
      oauthClientSecret: auth === "oauth" ? clientSecret : undefined,
    };

    if (auth === "oauth") {
      const key = `new:${entry?.id ?? "custom"}`;
      beginSignIn(key, origin, {
        connectorId: entry?.id ?? "custom",
        fresh: origin.kind === "connect" && Boolean(origin.anotherOf),
        create: async () => {
          const created = await createMcpServer(payload);
          applyIcon(created.id, values);
          newServers.current.set(created.id, created.updated_at);
          addServer(created);
          return created.id;
        },
      });
      return;
    }

    setConnectBusy(true);
    try {
      const probe = await testMcpServer({ url, headers });
      if (!sameConnectorView(viewRef.current, origin)) return;
      if (!probe.ok) {
        setConnectError(probe.reason ?? probe.error ?? t("settings.connectors.failed"));
        return;
      }
      const created = await createMcpServer(payload);
      applyIcon(created.id, values);
      addServer(created);
      void addMcpServersToChat([created.id], chatEpoch);
      recordProbe(created.id, newProbe(true, probe.tool_count));
      toast.success(`${name} · ${t("settings.connectors.connected")}`);
      setView({ kind: "detail", serverId: created.id });
      void check(created, { quiet: true });
    } catch (error) {
      setConnectError(errorText(error));
    } finally {
      if (mounted.current) setConnectBusy(false);
    }
  }

  const signingIn = (serverId: string) => {
    const state = signIn.states[signInKeyFor(signIn.states, serverId)];
    return Boolean(state && state.status !== "failed");
  };

  const statusFor = (server: McpServerConfig) =>
    connectorStatus(t, server, {
      authState: authState[server.id],
      probe: probes[server.id],
      checking: checking.has(server.id),
      signingIn: signingIn(server.id),
    });

  const deleteDialog = (
    <AlertDialog open={pendingDelete !== null} onOpenChange={(open) => !open && setPendingDelete(null)}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("settings.connectors.remove")} · {pendingDelete?.display_name}</AlertDialogTitle>
          <AlertDialogDescription>{t("settings.connectors.confirm")}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
          <AlertDialogAction
            variant="destructive"
            onClick={() => {
              const server = pendingDelete;
              setPendingDelete(null);
              if (server) void remove(server);
            }}
          >
            {t("common.delete")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );

  const dialogs = (
    <>
      {deleteDialog}
      <AlertDialog open={discarding !== null} onOpenChange={(open) => !open && setDiscarding(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t("skills.discardDraft")}</AlertDialogTitle>
            <AlertDialogDescription>{t("settings.connectors.discardHint")}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              variant="destructive"
              onClick={() => {
                discarding?.();
                setDiscarding(null);
              }}
            >
              {t("skills.discard")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
      <AlertDialog open={pendingClear !== null} onOpenChange={(open) => !open && setPendingClear(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>
              {t(pendingClear?.server ? "settings.connectors.clearData" : "settings.connectors.clearAllData")}
              {pendingClear?.server && ` · ${pendingClear.server.display_name}`}
            </AlertDialogTitle>
            <AlertDialogDescription>{t("settings.connectors.clearDataHint")}</AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction
              onClick={() => {
                const target = pendingClear;
                setPendingClear(null);
                if (target) void clearData(target.server);
              }}
            >
              {t("settings.connectors.clearData")}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  );

  const shown = view.kind === "list" && formView ? formView : view;
  let subpage: ReactNode = null;
  if (view.kind === "google") {
    const entries = catalog.filter((entry) => entry.category === "google");
    const byEntry = new Map<string, McpServerConfig>();
    for (const server of listed) {
      const entry = entryFor(server);
      if (entry?.category === "google" && !byEntry.has(entry.id)) byEntry.set(entry.id, server);
    }
    subpage = (
      <GoogleWorkspace
        entries={entries}
        busyIds={busyIds}
        onEnabledChange={(server, enabled) => void saveServer(server, { isEnabled: enabled })}
        servers={byEntry}
        statusFor={statusFor}
        authState={authState}
        signIn={signIn}
        busy={connectBusy}
        error={connectError}
        onBack={() => navigate({ kind: "list" })}
        onOpen={openServer}
        onChangeClient={async (previous, clientId, secret) => {
          setConnectBusy(true);
          setConnectError(null);
          try {
            await replaceGoogleClient(previous, clientId, secret);
            for (const server of byEntry.values()) {
              if (server.oauth_client_id === previous) resetConnection(server.id);
            }
            await reload();
            return true;
          } catch (error) {
            setConnectError(errorText(error));
            return false;
          } finally {
            setConnectBusy(false);
          }
        }}
        onConnect={(entry, clientId, clientSecret) => void connect(
          entry,
          { name: entry.name, url: entry.url, auth: "oauth", tokenHeader: "", token: "", clientId, clientSecret },
          null,
        )}
        onSignIn={(server) => beginSignIn(server.id, { kind: "google" }, { fresh: authState[server.id] === "expired" })}
      />
    );
  } else if (shown.kind === "connect") {
    const entry = shown.entryId ? (catalog.find((item) => item.id === shown.entryId) ?? null) : null;
    const editing = shown.editId ? (servers.find((row) => row.id === shown.editId) ?? null) : null;
    const anotherFrom = shown.anotherOf ? (servers.find((row) => row.id === shown.anotherOf) ?? null) : null;
    const key = editing ? editing.id : `new:${entry?.id ?? "custom"}`;
    const kindSwitch = entry || editing || draft ? undefined : (name: string, more: boolean) => (
      <>
        <PasteField onPaste={(pasted) => leaveForm(() => pasteConfig(pasted))} onTyped={setPasting} />
        <ServerKindSwitch
          value={shown.local ? "local" : "remote"}
          onChange={(kind) => leaveForm(() => navigate({ kind: "connect", entryId: null, local: kind === "local", name }), more)}
        />
      </>
    );
    const pasteConfig = (pasted: string) => {
      setView({ kind: "list" });
      setAddMode({ pasted });
    };
    const footerStart = kindSwitch && (
      <Button asChild={true} variant="ghost" size="sm" className="-ms-2 cursor-pointer text-muted-foreground focus-within:ring-1 focus-within:ring-ring">
        <label>
          <HugeiconsIcon icon={Upload01Icon} data-icon="inline-start" />
          {t("settings.connectors.dropConfig")}
          <input
            type="file" accept=".json,.jsonc,.toml" className="sr-only" data-paste-file=""
            onChange={(event) => {
              const file = event.target.files?.[0];
              event.target.value = "";
              void file?.text().then((config) => leaveForm(() => pasteConfig(config)));
            }}
          />
        </label>
      </Button>
    );
    subpage = shown.local ? (
      <ServerForm
        server={null}
        startName={shown.name}
        kindSwitch={kindSwitch}
        footerStart={footerStart}
        onTyped={setTyped}
        onPasteConfig={(pasted) => leaveForm(() => pasteConfig(pasted))}
        onBack={() => navigate({ kind: "list" })}
        onSaved={(saved) => {
          addServer(saved);
          void addMcpServersToChat([saved.id], chatEpoch);
          broadcastMcpServerChange();
          toast.success(`${saved.display_name} · ${t("settings.connectors.connected")}`);
          openServer(saved);
          void check(saved, { quiet: true });
        }}
      />
    ) : (
      <ConnectorConnect
        key={`${shown.entryId ?? "custom"}:${shown.editId ?? ""}:${shown.anotherOf ?? ""}`}
        another={anotherFrom && entry ? { name: anotherAccountName(entry.name, servers), from: anotherFrom } : null}
        entry={entry}
        editing={editing}
        draft={entry || editing ? null : draft ?? { name: shown.name ?? "", url: "", clientId: "" }}
        kindSwitch={kindSwitch}
        footerStart={footerStart}
        onTyped={setTyped}
        signIn={signIn.states[key]}
        busy={connectBusy}
        error={connectError ?? (signIn.states[key]?.status === "failed" ? signIn.states[key]?.error : null)}
        onBack={() => {
          if (signIn.states[key]) void signIn.cancel(key);
          navigate(editing ? { kind: "detail", serverId: editing.id }
            : anotherFrom ? { kind: "detail", serverId: anotherFrom.id } : { kind: "list" });
        }}
        onConnect={(values) => {
          void signIn.cancel(key);
          const extras = !entry && !editing && draft?.url === values.url.trim() ? draft.extras : {};
          void connect(entry, { ...values, ...extras }, editing);
        }}
        onReopen={() => signIn.reopen(key)}
        onCancelSignIn={() => void signIn.cancel(key)}
      />
    );
  } else if (view.kind === "settings") {
    const server = servers.find((row) => row.id === view.serverId);
    if (server) {
      const back: View = { kind: "detail", serverId: server.id };
      subpage = (
        <ServerForm
          key={server.id}
          server={server}
          onBack={() => navigate(back)}
          onSaved={(saved) => {
            applyServer(saved);
            resetConnection(saved.id);
            navigate(back);
            if (!saved.use_oauth) void check(saved);
          }}
        />
      );
    }
  } else if (view.kind === "detail") {
    const server = servers.find((row) => row.id === view.serverId);
    if (server) {
      const entry = entryFor(server);
      const signInKey = signInKeyFor(signIn.states, server.id);
      subpage = (
        <ConnectorDetail
          key={server.id}
          discordApp={probes[server.id]?.discordApp}
          telegramWebhook={probes[server.id]?.telegramWebhook}
          fromGoogle={view.fromGoogle}
          server={server}
          entry={entry}
          status={statusFor(server)}
          authState={authState[server.id]}
          account={accounts[server.id]}
          tools={tools[server.id]}
          toolsLoading={toolsLoading.has(server.id)}
          busy={busyIds.has(server.id)}
          checking={checking.has(server.id)}
          signIn={signIn.states[signInKey]}
          onBack={() => {
            void signIn.cancel(signInKey);
            setTab(tabOf(server));
            setView(view.fromGoogle ? { kind: "google" } : { kind: "list" });
          }}
          onEnabledChange={(enabled) => void saveServer(server, { isEnabled: enabled })}
          onSignIn={(fresh) => beginSignIn(server.id, view, { fresh, connectorId: entry?.id ?? "custom" })}
          onSignOut={() => void signOut(server)}
          onCheck={() => server.use_oauth && !authState[server.id] ? void reload() : void check(server)}
          onEdit={() => navigate(
            isLocalServer(server) || (!entry && Object.keys(server.headers).length > 1)
              ? { kind: "settings", serverId: server.id }
              : { kind: "connect", entryId: entry?.id ?? null, editId: server.id },
          )}
          onAddAccount={entry ? () => navigate({ kind: "connect", entryId: entry.id, anotherOf: server.id }) : undefined}
          onAllSettings={() => navigate({ kind: "settings", serverId: server.id })}
          onPermissionChange={(name, choice) => void saveServer(server, { permissions: { [name]: choice } })}
          onShareChange={(shared) => void saveServer(server, { shared })}
          onToolChoice={(tool, choice) => void saveServer(server, choice === "off"
            ? { tools: [tool], enabled: false }
            : { tools: [tool], enabled: true, permissions: { [tool.name]: choice } })}
          onDelete={() => setPendingDelete(server)}
          onClearData={() => setPendingClear({ server })}
          onToolsChange={(tools, enabled) => void saveServer(server, { tools, enabled })}
          onReopen={() => signIn.reopen(signInKey)}
          onCancelSignIn={() => void signIn.cancel(signInKey)}
        />
      );
    }
  }
  if (subpage && view.kind !== "list" && !inPopup(view)) {
    return (
      <div ref={topRef}>
        {subpage}
        {dialogs}
      </div>
    );
  }

  const matches = attentionFirst(
    listed.filter((server) => matchesConnector(server, entryFor(server), query)),
    statusFor,
  );
  const terms = query.toLowerCase().split(/\s+/).filter(Boolean);
  const named = (name: string) => terms.every((term) => name.toLowerCase().includes(term));
  // Built in and running here, so listed once set up, with on/off but no sign-in, address or remove.
  const localRows: Record<"apps" | "servers", ReactNode[]> = {
    apps: unslothServer && named("Unsloth (this app)")
      ? [
          <LocalAppRow
            key={UNSLOTH_APP_ID}
            id={UNSLOTH_APP_ID}
            name="Unsloth (this app)"
            logo={<ConnectorLogo connectorId={UNSLOTH_APP_ID} name="Unsloth" className="size-6" />}
            enabled={unslothServer.is_enabled}
            busy={localBusy === UNSLOTH_APP_ID}
            onEnabledChange={(enabled) => void toggleUnsloth(unslothServer, enabled)}
            onSettings={isOwner ? () => setStudioToolsOpen(true) : undefined}
            settingsLabel={t("settings.mcp.tools.title")}
            onClearData={() => setPendingClear({ server: unslothServer })}
          />,
        ]
      : [],
    servers: builtins
      .filter((app) => app.server_id && named(app.display_name))
      .map((app) => (
        <LocalAppRow
          key={app.builtin_id}
          id={app.builtin_id}
          name={app.display_name}
          logo={<EditorLogo editor={app.builtin_id} className="size-6" />}
          enabled={app.is_enabled}
          busy={localBusy === app.builtin_id}
          onEnabledChange={(enabled) => void toggleBuiltin(app, enabled)}
          onSettings={() => setManagedApp(app.builtin_id as ManagedAppId)}
          settingsLabel={t("shell.navigation.settings")}
          onClearData={() => {
            const server = servers.find((row) => row.id === app.server_id);
            if (server) setPendingClear({ server });
          }}
        />
      )),
  };
  const builtinTiles: GalleryTile[] =
    BUILTIN_TILES.filter(({ id }) => builtins.some((app) => app.builtin_id === id && !app.server_id)).map(({ id, name, description }) => ({
      id, label: name, description,
      icon: <AppIconFrame><EditorLogo editor={id} className="size-6" /></AppIconFrame>,
      onClick: () => setManagedApp(id),
    }));
  const savedPick = (pick: ServerPick) =>
    needsFolder(pick) ? undefined : listed.find((server) => pickForUrl(server.url)?.id === pick.id);
  const pickTiles = (group: ServerPick["group"]): GalleryTile[] => serverPicks()
    .filter((pick) => pick.group === group && !savedPick(pick))
    .map((pick) => ({ id: pick.id, label: pick.name, description: pick.description, onClick: () => setAddMode({ pick }) }));
  const pageGroups = [
    { title: t("settings.connectors.popular"), tiles: pickTiles("popular") },
    { title: t("settings.connectors.developers"), tiles: pickTiles("developers") },
    { title: t("settings.connectors.design"), tiles: builtinTiles },
  ]
    .map((group) => ({ ...group, tiles: group.tiles.filter((tile) => named(`${tile.label} ${tile.description} ${tile.id}`)) }))
    .filter((group) => group.tiles.length > 0);
  const found = local.filter((item) => {
    const text = [item.name, item.app, item.target, item.project, item.provider_name].join(" ").toLowerCase();
    return terms.every((term) => text.includes(term));
  });
  const gallery = {
    catalog,
    addedIds: new Set(listed.flatMap((server) => entryFor(server)?.id ?? [])),
    onPick: (entry: ConnectorEntry) => pickEntry(entry),
    onGoogle: () => navigate({ kind: "google" }),
    onAddUnsloth: unslothServer?.is_enabled ? null : () => {
      setAddMode(null);
      void addUnsloth();
    },
  };
  const foundRows = (items: readonly LocalServer[]) => items.length > 0 && (
    <section className="flex flex-col gap-3 pt-3" data-settings-label={t("settings.connectors.found")}>
      <AppSectionHeading title={t("settings.connectors.found")} />
      <div className={cn("-mx-3", DIVIDED_ROWS)}>
        {items.map((item) => {
          const state = signIn.states[localKey(item)];
          const adding = busyIds.has(localKey(item)) || Boolean(state && state.status !== "failed");
          return (
            <LocalConnection
              key={item.replacement ?? item.revision}
              item={item}
              adding={adding}
              needsClient={signsIn(item) && Boolean(item.needs_client || state?.needsClient)}
              onConnect={(id, secret) => void addLocal(item, id, secret)}
            />
          );
        })}
      </div>
    </section>
  );
  const inTab = matches.filter((server) => tabOf(server) === tab);
  const foundInTab = found.filter((item) => (item.connector_id ? "apps" : "servers") === tab);
  const tabs = [
    {
      id: "apps", label: t("settings.connectors.apps"), search: t("settings.connectors.searchConnectors"),
      count: listed.filter((server) => tabOf(server) === "apps").length + (unslothServer ? 1 : 0),
    },
    {
      id: "servers", label: t("settings.connectors.servers"), search: t("settings.connectors.searchServers"),
      count: listed.filter((server) => tabOf(server) === "servers").length + builtins.filter((app) => app.server_id).length,
    },
    {
      id: "skills", label: t("skills.title"), search: t("settings.connectors.searchSkills"),
      count: skills.length,
    },
  ] as const;
  const needsAttention = (id: AppsPageTab) =>
    id === "skills" ? skills.some((skill) => !skill.valid) : matches.some((server) => tabOf(server) === id && statusFor(server).action);
  const rows = tab === "skills" ? 0 : inTab.length + localRows[tab].length;
  const checkable = inTab.filter((server) => canAutoCheck(server, authState));
  const checkingAny = checkable.some((server) => checking.has(server.id));

  return (
    <div
      ref={topRef}
      className="@container flex max-w-[calc(760px*var(--ui-space-scale,1))] shrink-0 flex-col gap-4 pb-8"
      data-connectors-page=""
      onClickCapture={(event) => {
        const target = (event.target as HTMLElement).closest<HTMLElement>("[data-connector-tile], [data-connector-server]");
        if (!target) return;
        returnTo.current = {
          scroll: topRef.current?.closest("[data-settings-main-scroll]")?.scrollTop ?? 0,
          selector: target.dataset.connectorTile
            ? `[data-connector-tile="${CSS.escape(target.dataset.connectorTile)}"]`
            : `[data-connector-server="${CSS.escape(target.dataset.connectorServer ?? "")}"] button`,
        };
      }}
    >
      <header
        data-settings-label={t("settings.tabs.connectors")}
        className={SETTINGS_PAGE_HEADER}
      >
        <div className="flex min-w-0 flex-col gap-1.5">
          <h1 className="truncate font-heading text-[calc(1.5rem*var(--ui-font-scale,1))] leading-tight font-medium tracking-[-0.02em]">
            {t("settings.tabs.connectors")}
          </h1>
          <p className="text-ui-14 text-pretty text-muted-foreground">
            {t(tab === "apps" ? "settings.connectors.aboutApps" : tab === "servers" ? "settings.connectors.aboutServers" : "settings.connectors.aboutSkills")}
          </p>
        </div>
        <AddMenu
          onConnectApp={() => setAddMode("app")}
          onAddServer={setUpByHand}
          onNewSkill={() => {
            setTab("skills");
            setSkillsView({ kind: "new" });
          }}
        />
      </header>
      <AddDialog
        mode={addMode}
        form={subpage}
        formOpen={inPopup(view)}
        onMode={setAddMode}
        onCloseForm={() => leaveForm(() => {
          void signIn.cancel("new:custom");
          navigate({ kind: "list" });
        }, typed.current || pasting.current)}
        onLeave={leaveForm}
        onTyped={setTyped}
        apps={gallery}
        onSettings={(server) => {
          setAddMode(null);
          openServer(server);
        }}
        onByHand={setUpByHand}
        onBackToSkills={() => {
          setAddMode(null);
          setSkillsView({ kind: "new" });
        }}
        onAdded={({ server, toolCount }) => {
          addServer(server);
          applyServer(server);
          void addMcpServersToChat([server.id], chatEpoch);
          broadcastMcpServerChange();
          if (toolCount !== null) recordProbe(server.id, newProbe(true, toolCount));
          return toolCount === null ? Promise.resolve() : check(server, { quiet: true });
        }}
        onSignIn={signInTo}
        onSkillsAdded={(added) => {
          setAddMode(null);
          setTab("skills");
          if (added.length === 1) {
            setSkillsView({ kind: "skill", key: skillKey(added[0]) });
          }
        }}
      />
      <ManagedAppDialog app={managedApp} servers={servers} onClose={() => setManagedApp(null)} />
      <RemoteToolsPausedNotice />
      <McpOauthSignins active={listed.some((server) => server.use_oauth && server.oauth_flow !== "web")} servers={servers} />
      <Tabs value={tab} onValueChange={(next) => setTab(next as AppsPageTab)} className="gap-3 pt-3">
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-3">
          <TabsList unstyled={true} aria-label={t("settings.tabs.connectors")} className="-ms-3.5 max-w-full flex-wrap justify-start gap-1 @max-[430px]:-ms-2.5">
            {tabs.map(({ id, label, count }) => (
              <TabsTrigger
                key={id}
                value={id}
                className="h-9 flex-none rounded-full px-3.5 @max-[430px]:px-2.5 text-ui-14 font-medium text-muted-foreground"
                indicatorClassName="rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(7%*var(--contrast-wash-gain,1)),transparent)]"
                data-apps-tab={id}
              >
                <span className="flex items-center gap-2">
                  {label}
                  {loaded && <span className="font-normal tabular-nums text-muted-foreground">{count}</span>}
                  {id !== tab && needsAttention(id) && (
                    <span aria-hidden={true} data-apps-tab-attention="" className="size-1.5 rounded-full bg-amber-500" />
                  )}
                </span>
              </TabsTrigger>
            ))}
          </TabsList>
          <div className={cn("flex min-w-0 gap-2 @max-[660px]:w-full", tab === "apps" ? "w-72" : "flex-1 basis-80")}>
            <ConnectorSearch value={query} onChange={setQuery} label={tabs.find(({ id }) => id === tab)?.search ?? ""} />
            {tab !== "apps" && (
              <AddButton icon={tab === "servers" ? McpServerIcon : Scroll01Icon} onClick={() => (tab === "servers" ? setUpByHand() : setSkillsView({ kind: "new" }))}>
                {t(tab === "servers" ? "settings.connectors.addMcp" : "skills.newSkill")}
              </AddButton>
            )}
          </div>
        </div>
        <TabsContent value={tab} className="flex flex-col gap-6">
          {isOwner ? <StudioMcpToolsDialog open={studioToolsOpen} onOpenChange={setStudioToolsOpen} /> : null}
          {tab !== "skills" && rows > 0 && (
            <section className="flex flex-col gap-3 pt-3" data-settings-label={t(tab === "apps" ? "settings.connectors.yours" : "settings.connectors.yourServers")}>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <AppSectionHeading title={t(tab === "apps" ? "settings.connectors.yours" : "settings.connectors.yourServers")} />
                {checkable.length > 0 && (
                  <Tooltip>
                    <TooltipTrigger asChild={true}>
                      <Button
                        type="button" variant="ghost" size="sm"
                        className="h-[calc(22px*var(--ui-space-scale,1))] gap-1 px-1.5 text-ui-13 text-muted-foreground hover:text-foreground"
                        disabled={checkingAny}
                        onClick={() => checkable.forEach((server) => void check(server, { quiet: true }))}
                      >
                        {checkingAny ? <Spinner className="size-3.5" /> : <HugeiconsIcon icon={Refresh01Icon} className="size-3.5" />}
                        {checkingAny ? t("settings.apiKeys.decisionApi.checking") : t("settings.connectors.checkAll")}
                      </Button>
                    </TooltipTrigger>
                    <TooltipContent align="end" className="max-w-[calc(260px*var(--ui-space-scale,1))] text-ui-11 leading-snug">
                      {t("settings.connectors.checkAllHint")}
                    </TooltipContent>
                  </Tooltip>
                )}
              </div>
              <div className={cn("-mx-3", DIVIDED_ROWS)}>
                {inTab.map((server) => {
                  const entry = entryFor(server);
                  return (
                    <ConnectorRow
                      key={server.id}
                      server={server}
                      connectorId={serverLogoId(server.url, entry?.id)}
                      status={statusFor(server)}
                      source={entry && entry.name === server.display_name ? "" : isLocalServer(server)
                        ? t("settings.connectors.runsHere", { program: serverLabel(server) }) : serverLabel(server)}
                      busy={busyIds.has(server.id)}
                      checking={checking.has(server.id)}
                      signingIn={signingIn(server.id)}
                      onOpen={() => openServer(server)}
                      onSignIn={() => {
                        openServer(server);
                        beginSignIn(server.id, { kind: "detail", serverId: server.id }, {
                          connectorId: entryFor(server)?.id ?? "custom",
                          fresh: authState[server.id] === "expired",
                        });
                      }}
                      onCheck={() => server.use_oauth && !authState[server.id] ? void reload() : void check(server)}
                      onDelete={() => setPendingDelete(server)}
                      onClearData={() => setPendingClear({ server })}
                      onEnabledChange={(enabled) => void saveServer(server, { isEnabled: enabled })}
                    />
                  );
                })}
                {localRows[tab]}
              </div>
            </section>
          )}
          {tab === "servers" && loaded && rows + foundInTab.length + pageGroups.length === 0 && (
            <p role="status" className="py-10 text-center text-sm text-muted-foreground">{t("shell.commandPalette.noResults")}</p>
          )}
          {tab === "servers" && localWarnings.length > 0 && (
            <div role="alert" className="text-sm text-muted-foreground">
              {localWarnings.slice(0, 5).map((warning, index) => <p key={index}>{warning}</p>)}
              <Button type="button" size="sm" variant="outline" onClick={loadLocal}>{t("desktopStartup.retry")}</Button>
            </div>
          )}
          {foundRows(foundInTab)}
          {tab === "servers" && pageGroups.map((group) => <TileSection key={group.title} {...group} />)}
          {tab === "skills" && (
            <SkillsSection
              query={query}
              onNew={() => setSkillsView({ kind: "new" })}
              onOpen={(skill) => setSkillsView({ kind: "skill", key: skillKey(skill) })}
            />
          )}
          <ChatSkillsDialog
            target={skillsView}
            onClose={() => setSkillsView(null)}
            onImport={(from) => {
              setSkillsView(null);
              setAddMode(from);
            }}
          />
          {tab === "skills" ? null : !loaded || (tab === "apps" && catalogLoading) ? (
            <div role="status" className="flex items-center gap-2 py-6 text-sm text-muted-foreground">
              <Spinner className="size-4" /> {t("common.loading")}
            </div>
          ) : tab !== "apps" ? null : catalogError ? (
            <div className="flex flex-col items-start gap-2">
              <ConnectorError>{catalogError}</ConnectorError>
              <Button type="button" size="sm" variant="outline" onClick={loadCatalog}>{t("desktopStartup.retry")}</Button>
            </div>
          ) : (
            <ConnectorGallery {...gallery} query={query} hasSavedResults={rows > 0 || foundInTab.length > 0} />
          )}
          {tab !== "skills" && servers.length > 0 && !terms.length && (
            <section
              data-app-data=""
              data-settings-label={t("settings.connectors.appData")}
              className="flex items-center justify-between gap-6 border-t border-border/60 pt-5"
            >
              <div className="flex min-w-0 flex-col gap-0.5">
                <h2 className="text-ui-14 font-medium text-foreground">{t("settings.connectors.appData")}</h2>
                <p className="text-ui-13 leading-relaxed text-muted-foreground">{t("settings.connectors.clearDataHint")}</p>
              </div>
              <Button type="button" size="sm" variant="outline" className="shrink-0" onClick={() => setPendingClear({ server: null })}>
                {t("settings.connectors.clearAllData")}
              </Button>
            </section>
          )}
        </TabsContent>
      </Tabs>
      {dialogs}
    </div>
  );
}
