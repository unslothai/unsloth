// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import { refreshToolCallsPaused } from "@/config/env";
import {
  RemoteToolsPausedNotice,
  createMcpServer,
  deleteMcpServer,
  listMcpServerTools,
  listMcpServers,
  mcpErrorStatus,
  type McpServerConfig,
  type McpServerToolInfo,
  refreshMcpServerTools,
  subscribeToMcpServerMutationSettlements,
  testMcpServer,
  updateMcpServer,
} from "@/features/chat";
import { SettingsSection } from "@/features/settings";
import { isTauri } from "@/lib/api-base";
import { Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type Dispatch,
  type SetStateAction,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { toast } from "sonner";
import {
  type ConnectorAuthState,
  type ConnectorEntry,
  listConnectorAuthState,
  listConnectorCatalog,
  signOutConnector,
  replaceGoogleClient,
} from "./api";
import { type ConnectValues, ConnectorConnect } from "./connector-connect";
import { ConnectorDetail } from "./connector-detail";
import { ConnectorGallery } from "./connector-gallery";
import {
  type ConnectorProbe,
  type ConnectorView,
  connectorForServer,
  connectorEdits,
  connectorStatus,
  isRemoteServer,
  sameConnectorView,
  serverHost,
  tokenHeaders,
} from "./connector-model";
import { ConnectorRow } from "./connector-row";
import { useConnectorsDeepLink } from "./deep-link-store";
import { GoogleWorkspace } from "./google-workspace";
import { connectorCallbackUrl, type SignInResult, useConnectorSignIn } from "./use-connector-sign-in";

type View = ConnectorView;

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

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

export function ConnectorsPage() {
  const t = useT();
  const [catalog, setCatalog] = useState<ConnectorEntry[]>([]);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [servers, setServers] = useState<McpServerConfig[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [authState, setAuthState] = useState<Record<string, ConnectorAuthState>>({});
  const [probes, setProbes] = useState<Record<string, ConnectorProbe>>(freshProbes);
  const [checking, setChecking] = useState<ReadonlySet<string>>(() => new Set());
  const [busyIds, setBusyIds] = useState<ReadonlySet<string>>(() => new Set());
  const [view, setView] = useState<View>({ kind: "list" });
  const [connectBusy, setConnectBusy] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<McpServerConfig | null>(null);
  const [tools, setTools] = useState<Record<string, McpServerToolInfo[] | null>>({});
  const [toolsLoading, setToolsLoading] = useState<ReadonlySet<string>>(() => new Set());
  const [toolsFailed, setToolsFailed] = useState<ReadonlySet<string>>(() => new Set());
  const [signInPrompt, setSignInPrompt] = useState<string | null>(null);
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
        listConnectorAuthState().catch(() => null),
      ]);
      if (!mounted.current || revision.current !== currentRevision) return rows;
      setServers(rows);
      if (states) setAuthState(states);
      setLoaded(true);
      return rows;
    } catch (error) {
      if (!mounted.current) return;
      setLoaded(true);
      toast.error(t("settings.tabs.connectors"), { description: errorText(error) });
    }
  }, [t]);

  useEffect(() => {
    void refreshToolCallsPaused();
    // eslint-disable-next-line react-hooks/set-state-in-effect -- loads the list on mount
    void reload();
    listConnectorCatalog()
      .then((entries) => mounted.current && setCatalog(entries))
      .catch((error) => toast.error(t("settings.connectors.failed"), { description: errorText(error) }))
      .finally(() => mounted.current && setCatalogLoading(false));
    return subscribeToMcpServerMutationSettlements((epoch) => void reload(epoch));
  }, [reload, t]);

  const listed = useMemo(() => servers.filter(isRemoteServer), [servers]);
  const entryFor = useCallback(
    (server: McpServerConfig) => connectorForServer(server, catalog),
    [catalog],
  );
  const addedIds = useMemo(() => {
    const ids = new Set<string>();
    for (const server of listed) {
      const entry = entryFor(server);
      if (entry) ids.add(entry.id);
    }
    return ids;
  }, [listed, entryFor]);

  const setFlag = (
    setter: Dispatch<SetStateAction<ReadonlySet<string>>>,
    id: string,
    on: boolean,
  ) =>
    setter((current) => {
      const next = new Set(current);
      if (on) next.add(id);
      else next.delete(id);
      return next;
    });

  const recordProbe = useCallback((serverId: string, probe: ConnectorProbe | null) => {
    if (probe) probeCache.set(serverId, probe);
    else probeCache.delete(serverId);
    if (!mounted.current) return;
    setProbes((current) => {
      const next = { ...current };
      if (probe) next[serverId] = probe;
      else delete next[serverId];
      return next;
    });
  }, []);

  const loadTools = useCallback(async (serverId: string) => {
    setFlag(setToolsLoading, serverId, true);
    setFlag(setToolsFailed, serverId, false);
    try {
      const list = await listMcpServerTools(serverId);
      if (mounted.current) setTools((current) => ({ ...current, [serverId]: list }));
    } catch (error) {
      let list: McpServerToolInfo[] | null = null;
      // 409: the backend has no tool list for this server yet (restart, or just turned on).
      if (mcpErrorStatus(error) === 409) {
        const result = await refreshMcpServerTools(serverId).catch(() => null);
        if (result) {
          recordProbe(serverId, {
            ok: result.ok,
            toolCount: result.tool_count,
            error: result.error,
            checkedAt: Date.now(),
          });
        }
        if (result?.ok) list = await listMcpServerTools(serverId).catch(() => null);
      }
      if (!mounted.current) return;
      setTools((current) => ({ ...current, [serverId]: list }));
      setFlag(setToolsFailed, serverId, list === null);
    } finally {
      if (mounted.current) setFlag(setToolsLoading, serverId, false);
    }
  }, [recordProbe]);

  const check = useCallback(
    async (server: McpServerConfig, { quiet = false } = {}) => {
      setFlag(setChecking, server.id, true);
      try {
        const result = await refreshMcpServerTools(server.id);
        recordProbe(server.id, {
          ok: result.ok,
          toolCount: result.tool_count,
          error: result.error,
          checkedAt: Date.now(),
        });
        if (result.ok) void loadTools(server.id);
        if (!quiet && !result.ok) {
          toast.error(`${server.display_name} · ${t("settings.connectors.failed")}`, {
            description: result.error ?? undefined,
          });
        }
      } catch (error) {
        recordProbe(server.id, {
          ok: false,
          toolCount: 0,
          error: errorText(error),
          checkedAt: Date.now(),
        });
      } finally {
        if (mounted.current) setFlag(setChecking, server.id, false);
      }
    },
    [loadTools, recordProbe, t],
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
        recordProbe(serverId, {
          ok: true,
          toolCount: result.toolCount ?? 0,
          error: null,
          checkedAt: Date.now(),
        });
        const rows = await reload();
        const server = rows?.find((row) => row.id === serverId);
        if (!server || !mounted.current) return;
        toast.success(`${server.display_name} · ${t("settings.connectors.connected")}`, {
          description: initialRevision ? t("settings.connectors.off") : undefined,
        });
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
      if (mounted.current) await reload();
      if (result.cancelled) return;
      if (mounted.current && stillThere()) setConnectError(result.error);
      if (result.error) toast.error(t("settings.connectors.failed"), { description: result.error });
    },
    [loadTools, recordProbe, reload, t],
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
      if (!server.is_enabled || autoChecked.current.has(server.id) || probes[server.id]) continue;
      if (server.use_oauth && (server.oauth_flow !== "web" || authState[server.id] !== "signed_in")) continue;
      autoChecked.current.add(server.id);
      // eslint-disable-next-line react-hooks/set-state-in-effect -- probes each server once
      void check(server, { quiet: true });
    }
  }, [loaded, listed, authState, probes, check]);

  const deepLink = useConnectorsDeepLink((state) => state.serverId);
  useEffect(() => {
    if (!deepLink || !loaded) return;
    const { serverId, signIn: wantsSignIn } = useConnectorsDeepLink.getState().consume();
    const server = listed.find((row) => row.id === serverId);
    if (!server) return;
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the deep link is consumed once
    setView({ kind: "detail", serverId: server.id });
    void loadTools(server.id);
    if (!wantsSignIn || !server.use_oauth) return;
    // Browsers block a popup opened outside a click; the desktop app uses the system browser.
    if (isTauri) beginSignIn(server.id, { kind: "detail", serverId: server.id });
    else setSignInPrompt(server.id);
  }, [deepLink, loaded, listed, loadTools, beginSignIn]);

  useEffect(() => {
    viewRef.current = view;
  }, [view]);

  useEffect(() => {
    topRef.current?.closest("[data-settings-scroll], .overflow-y-auto")?.scrollTo?.({ top: 0 });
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

  async function setEnabled(server: McpServerConfig, enabled: boolean) {
    setServers((current) =>
      current.map((row) => (row.id === server.id ? { ...row, is_enabled: enabled } : row)),
    );
    await withBusy(server.id, async () => {
      try {
        applyServer(await updateMcpServer(server.id, { isEnabled: enabled }));
      } catch (error) {
        applyServer(server);
        throw error;
      }
    });
  }

  async function setDisabledTools(server: McpServerConfig, disabledTools: string[]) {
    const previous = server.disabled_tools ?? [];
    applyServer({ ...server, disabled_tools: disabledTools });
    await withBusy(server.id, async () => {
      try {
        applyServer(await updateMcpServer(server.id, { disabledTools }));
      } catch (error) {
        applyServer({ ...server, disabled_tools: previous });
        throw error;
      }
    });
  }

  async function signOut(server: McpServerConfig) {
    await withBusy(server.id, async () => {
      applyServer(await signOutConnector(server.id));
      recordProbe(server.id, null);
      setTools((current) => ({ ...current, [server.id]: null }));
      setAuthState((current) => ({ ...current, [server.id]: "signed_out" }));
      toast.success(`${server.display_name} · ${t("settings.connectors.signedOut")}`);
    });
  }

  async function remove(server: McpServerConfig) {
    await withBusy(server.id, async () => {
      if (signIn.states[server.id]) await signIn.cancel(server.id);
      await deleteMcpServer(server.id);
      recordProbe(server.id, null);
      setServers((current) => current.filter((row) => row.id !== server.id));
      if (view.kind === "detail" && view.serverId === server.id) setView({ kind: "list" });
    });
  }

  function openServer(server: McpServerConfig) {
    setView({ kind: "detail", serverId: server.id });
    if (tools[server.id] === undefined) void loadTools(server.id);
  }

  function pick(entry: ConnectorEntry) {
    const existing = listed.find((server) => entryFor(server)?.id === entry.id);
    setConnectError(null);
    if (existing) {
      openServer(existing);
      return;
    }
    setView({ kind: "connect", entryId: entry.id });
  }

  async function connect(entry: ConnectorEntry | null, values: ConnectValues, editing: McpServerConfig | null) {
    setConnectError(null);
    const auth = entry ? entry.auth : values.auth;
    const url = (entry?.url ?? values.url).trim();
    const name = (entry?.name ?? values.name).trim();
    const headers =
      auth === "token" && values.token.trim()
        ? entry
          ? tokenHeaders(entry, values.token)
          : { [values.tokenHeader.trim() || "Authorization"]: values.token.trim() }
        : undefined;
    const clientId = values.clientId.trim() || null;
    const clientSecret = values.clientSecret || undefined;

    if (editing) {
      const edits = connectorEdits(editing, {
        name, url: entry ? editing.url : url, auth, headers, clientId, clientSecret, catalog: Boolean(entry),
      });
      const save = async () => {
        if (Object.keys(edits).length === 0) return editing;
        if (edits.headers && auth === "token") {
          const result = await testMcpServer({ url: edits.url ?? editing.url, headers: edits.headers });
          if (!result.ok) throw new Error(result.error ?? t("settings.connectors.failed"));
        }
        const updated = await updateMcpServer(editing.id, edits);
        applyServer(updated);
        recordProbe(updated.id, null);
        setTools((current) => {
          const next = { ...current };
          delete next[updated.id];
          return next;
        });
        return updated;
      };
      const signInChanged =
        auth === "oauth" &&
        (!editing.use_oauth ||
          url !== editing.url ||
          clientId !== (editing.oauth_client_id ?? null) ||
          Boolean(clientSecret));
      if (signInChanged) {
        const detail: View = { kind: "detail", serverId: editing.id };
        setView(detail);
        beginSignIn(editing.id, detail, { create: async () => (await save()).id });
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
      url,
      isEnabled: false,
      useOauth: auth === "oauth",
      oauthFlow: auth === "oauth" ? ("web" as const) : null,
      connectorId: entry?.id ?? null,
      headers,
      oauthClientId: auth === "oauth" ? clientId : null,
      oauthClientSecret: auth === "oauth" ? clientSecret : undefined,
    };

    if (auth === "oauth") {
      const key = `new:${entry?.id ?? "custom"}`;
      beginSignIn(key, viewRef.current, {
        create: async () => {
          const created = await createMcpServer(payload);
          newServers.current.set(created.id, created.updated_at);
          setServers((current) => current.some((row) => row.id === created.id) ? current : [...current, created]);
          return created.id;
        },
      });
      return;
    }

    setConnectBusy(true);
    try {
      const probe = await testMcpServer({ url, headers });
      if (!probe.ok) {
        setConnectError(probe.error ?? t("settings.connectors.failed"));
        return;
      }
      const created = await createMcpServer(payload);
      setServers((current) => current.some((row) => row.id === created.id) ? current : [...current, created]);
      recordProbe(created.id, {
        ok: true,
        toolCount: probe.tool_count,
        error: null,
        checkedAt: Date.now(),
      });
      toast.success(`${name} · ${t("settings.connectors.connected")}`, {
        description: t("settings.connectors.off"),
      });
      setView({ kind: "detail", serverId: created.id });
      void check(created, { quiet: true });
    } catch (error) {
      setConnectError(errorText(error));
    } finally {
      if (mounted.current) setConnectBusy(false);
    }
  }

  const statusFor = (server: McpServerConfig) =>
    connectorStatus(t, server, {
      authState: authState[server.id],
      probe: probes[server.id],
      checking: checking.has(server.id),
      signingIn: Boolean(signIn.states[server.id] && signIn.states[server.id].status !== "failed"),
    });

  const deleteDialog = (
    <AlertDialog
      open={pendingDelete !== null}
      onOpenChange={(open) => {
        if (!open) setPendingDelete(null);
      }}
    >
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>{t("settings.connectors.remove")} · {pendingDelete?.display_name}</AlertDialogTitle>
          <AlertDialogDescription>
            {t("settings.connectors.confirm")}
          </AlertDialogDescription>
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
            {t("settings.connectors.removeAction")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );

  if (view.kind === "google") {
    const googleEntries = catalog.filter((entry) => entry.category === "google");
    const byEntry = new Map<string, McpServerConfig>();
    for (const server of listed) {
      const entry = entryFor(server);
      if (entry?.category === "google") byEntry.set(entry.id, server);
    }
    return (
      <div ref={topRef}>
        <GoogleWorkspace
          entries={googleEntries}
          servers={byEntry}
          callbackUrl={connectorCallbackUrl()}
          statusFor={statusFor}
          authState={authState}
          signIn={(key) => signIn.states[key]}
          busy={connectBusy}
          error={connectError}
          onBack={() => {
            setConnectError(null);
            setView({ kind: "list" });
          }}
          onOpen={openServer}
          onChangeClient={async (previous, clientId, secret) => {
            setConnectBusy(true);
            setConnectError(null);
            try {
              await replaceGoogleClient(previous, clientId, secret);
              for (const server of byEntry.values()) {
                if (server.oauth_client_id !== previous) continue;
                recordProbe(server.id, null);
                setTools((current) => ({ ...current, [server.id]: null }));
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
          onConnect={(entry, clientId, clientSecret) => {
            setConnectError(null);
            void connect(
              entry,
              {
                name: entry.name,
                url: entry.url,
                auth: "oauth",
                tokenHeader: "",
                token: "",
                clientId,
                clientSecret,
              },
              null,
            );
          }}
          onSignIn={(server) => beginSignIn(server.id, { kind: "google" }, { fresh: authState[server.id] === "expired" })}
          onReopen={(key) => signIn.reopen(key)}
          onCancel={(key) => void signIn.cancel(key)}
        />
        {deleteDialog}
      </div>
    );
  }

  if (view.kind === "connect") {
    const entry = view.entryId ? (catalog.find((item) => item.id === view.entryId) ?? null) : null;
    const editing = view.editId ? (servers.find((row) => row.id === view.editId) ?? null) : null;
    const key = editing ? editing.id : `new:${entry?.id ?? "custom"}`;
    return (
      <div ref={topRef}>
        <ConnectorConnect
          key={`${view.entryId ?? "custom"}:${view.editId ?? ""}`}
          entry={entry}
          editing={editing}
          callbackUrl={connectorCallbackUrl()}
          signIn={signIn.states[key]}
          busy={connectBusy}
          error={connectError ?? (signIn.states[key]?.status === "failed" ? signIn.states[key]?.error : null)}
          onBack={() => {
            if (signIn.states[key]) void signIn.cancel(key);
            setConnectError(null);
            setView(editing ? { kind: "detail", serverId: editing.id } : { kind: "list" });
          }}
          onConnect={(values) => {
            signIn.dismiss(key);
            void connect(entry, values, editing);
          }}
          onReopen={() => signIn.reopen(key)}
          onCancelSignIn={() => void signIn.cancel(key)}
        />
      </div>
    );
  }

  if (view.kind === "detail") {
    const server = servers.find((row) => row.id === view.serverId);
    if (server) {
      const entry = entryFor(server);
      return (
        <div ref={topRef}>
          <ConnectorDetail
            server={server}
            entry={entry}
            status={statusFor(server)}
            authState={authState[server.id]}
            tools={tools[server.id] ?? null}
            toolsLoading={toolsLoading.has(server.id)}
            toolsFailed={toolsFailed.has(server.id)}
            busy={busyIds.has(server.id)}
            checking={checking.has(server.id)}
            signIn={signIn.states[server.id]}
            signInPrompted={signInPrompt === server.id}
            onBack={() => {
              signIn.dismiss(server.id);
              setSignInPrompt(null);
              setView({ kind: "list" });
            }}
            onEnabledChange={(enabled) => void setEnabled(server, enabled)}
            onSignIn={(fresh) => {
              setSignInPrompt(null);
              beginSignIn(server.id, view, { fresh });
            }}
            onSignOut={() => void signOut(server)}
            onCheck={() => void check(server)}
            onEdit={() => {
              setConnectError(null);
              setView({ kind: "connect", entryId: entry?.id ?? null, editId: server.id });
            }}
            onDelete={() => setPendingDelete(server)}
            onToolsChange={(disabled) => void setDisabledTools(server, disabled)}
            onReopen={() => signIn.reopen(server.id)}
            onCancelSignIn={() => void signIn.cancel(server.id)}
          />
          {deleteDialog}
        </div>
      );
    }
  }

  const toolTotal = listed.reduce((sum, server) => {
    const probe = probes[server.id];
    if (!server.is_enabled || !probe?.ok) return sum;
    return sum + Math.max(0, probe.toolCount - (server.disabled_tools?.length ?? 0));
  }, 0);
  const checkingAny = listed.some((server) => checking.has(server.id));

  return (
    <div ref={topRef} className="settings-page min-h-0" data-connectors-page="">
      <header data-settings-label={t("settings.tabs.connectors")} className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-wrap items-start justify-between gap-3 pe-10">
        <div className="flex min-w-0 flex-col gap-1">
          <h1 className="text-xl font-semibold font-heading">{t("settings.tabs.connectors")}</h1>
          <p className="text-xs text-muted-foreground">
            {t("settings.connectors.off")} {t("settings.connectors.scope")}
          </p>
        </div>
      </header>

      <div className="max-w-[calc(760px*var(--ui-space-scale,1))]">
        <RemoteToolsPausedNotice />
        <SettingsSection
          title={`${t("settings.tabs.connectors")} (${listed.length})`}
          description={`${t("settings.mcp.tools.title")} · ${toolTotal} ${t("settings.mcp.status.on")}`}
          action={
            listed.length > 0 ? (
              <Button
                type="button"
                variant="ghost"
                size="sm"
                className="h-7 px-2 text-xs text-muted-foreground hover:text-foreground"
                disabled={checkingAny}
                onClick={() => {
                  for (const server of listed) {
                    if (!server.is_enabled) continue;
                    if (server.use_oauth && (server.oauth_flow !== "web" || authState[server.id] !== "signed_in")) continue;
                    void check(server, { quiet: true });
                  }
                }}
                title={t("settings.connectors.checkAll")}
              >
                {checkingAny ? (
                  <Spinner className="size-3.5" data-icon="inline-start" />
                ) : (
                  <HugeiconsIcon icon={Refresh01Icon} data-icon="inline-start" />
                )}
                {checkingAny ? t("settings.apiKeys.decisionApi.checking") : t("settings.connectors.checkAll")}
              </Button>
            ) : undefined
          }
        >
          {listed.length === 0 ? (
            <div className="py-3 text-xs text-muted-foreground">
              {loaded ? t("settings.connectors.add") : t("settings.connectors.loading")}
            </div>
          ) : (
            listed.map((server) => {
              const entry = entryFor(server);
              return (
                <ConnectorRow
                  key={server.id}
                  server={server}
                  connectorId={entry?.id ?? null}
                  status={statusFor(server)}
                  source={entry && entry.name === server.display_name ? "" : serverHost(server.url)}
                  busy={busyIds.has(server.id)}
                  checking={checking.has(server.id)}
                  signingIn={Boolean(signIn.states[server.id] && signIn.states[server.id].status !== "failed")}
                  onOpen={() => openServer(server)}
                  onSignIn={() => {
                    openServer(server);
                    beginSignIn(server.id, { kind: "detail", serverId: server.id }, {
                      fresh: authState[server.id] === "expired",
                    });
                  }}
                  onCheck={() => void check(server)}
                  onDelete={() => setPendingDelete(server)}
                  onEnabledChange={(enabled) => void setEnabled(server, enabled)}
                />
              );
            })
          )}
        </SettingsSection>
      </div>

      <div className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-col gap-3 pb-8">
        <ConnectorGallery
          catalog={catalog}
          addedIds={addedIds}
          loading={catalogLoading}
          onPick={pick}
          onCustom={() => {
            setConnectError(null);
            setView({ kind: "connect", entryId: null });
          }}
          onGoogle={() => {
            setConnectError(null);
            setView({ kind: "google" });
          }}
          googleConnected={listed.filter((server) => entryFor(server)?.category === "google").length}
        />
      </div>
      {deleteDialog}
    </div>
  );
}
