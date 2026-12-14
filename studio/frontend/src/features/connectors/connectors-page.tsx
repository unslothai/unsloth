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
import { isTauri } from "@/lib/api-base";
import { PlusIcon } from "lucide-react";
import { ConnectorError, ConnectorSearch } from "./connector-layout";
import { Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type Dispatch,
  type SetStateAction,
  useCallback,
  useEffect,
  useLayoutEffect,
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
  matchesConnector,
  probeRequiresSignIn,
  sameConnectorView,
  serverHost,
  signInKeyFor,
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

// Checks and tool listings can finish out of order or after an account switch.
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

export function ConnectorsPage() {
  const t = useT();
  const [catalog, setCatalog] = useState<ConnectorEntry[]>([]);
  const [query, setQuery] = useState("");
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const returnTo = useRef<{ scroll: number; selector: string } | null>(null);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [servers, setServers] = useState<McpServerConfig[]>([]);
  const [loaded, setLoaded] = useState(false);
  const [authState, setAuthState] = useState<Record<string, ConnectorAuthState>>({});
  const [probes, setProbes] = useState<Record<string, ConnectorProbe>>(freshProbes);
  const { pending: checking, begin: beginCheck, clear: clearCheck } = useConnectorRequests();
  const [busyIds, setBusyIds] = useState<ReadonlySet<string>>(() => new Set());
  const [view, setView] = useState<View>({ kind: "list" });
  const [connectBusy, setConnectBusy] = useState(false);
  const [connectError, setConnectError] = useState<string | null>(null);
  const [pendingDelete, setPendingDelete] = useState<McpServerConfig | null>(null);
  const [tools, setTools] = useState<Record<string, McpServerToolInfo[] | null>>({});
  const { pending: toolsLoading, begin: beginListing, clear: clearListing } = useConnectorRequests();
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

  const loadCatalog = useCallback(() => {
    setCatalogLoading(true);
    setCatalogError(null);
    listConnectorCatalog()
      .then((entries) => mounted.current && setCatalog(entries))
      .catch((error) => mounted.current && setCatalogError(errorText(error)))
      .finally(() => mounted.current && setCatalogLoading(false));
  }, []);

  useEffect(() => {
    void refreshToolCallsPaused();
    // eslint-disable-next-line react-hooks/set-state-in-effect -- loads the list on mount
    void reload();
    loadCatalog();
    return subscribeToMcpServerMutationSettlements((epoch) => void reload(epoch));
  }, [loadCatalog, reload]);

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
    setFlag(setToolsFailed, serverId, false);
  }, [clearCheck, clearListing, recordProbe]);

  const loadTools = useCallback(async (serverId: string) => {
    const currentRequest = beginListing(serverId);
    try {
      let list: McpServerToolInfo[];
      try {
        list = await listMcpServerTools(serverId, { permissions: true });
      } catch (error) {
        // 409: the backend has no tool list for this server yet, e.g. after a restart.
        if (mcpErrorStatus(error) !== 409) throw error;
        const result = await refreshMcpServerTools(serverId);
        if (!result.ok) throw error;
        list = await listMcpServerTools(serverId, { permissions: true });
      }
      if (!mounted.current || !currentRequest()) return;
      setTools((current) => ({ ...current, [serverId]: list }));
      setFlag(setToolsFailed, serverId, false);
      const probe = probeCache.get(serverId);
      if (probe?.ok) {
        recordProbe(serverId, {
          ...probe,
          toolCount: list.length,
          toolNames: list.map((tool) => tool.name),
        });
      }
    } catch {
      if (!mounted.current || !currentRequest()) return;
      setTools((current) => ({ ...current, [serverId]: null }));
      setFlag(setToolsFailed, serverId, true);
    } finally {
      if (mounted.current && currentRequest()) clearListing(serverId);
    }
  }, [beginListing, clearListing, recordProbe]);

  const check = useCallback(
    async (server: McpServerConfig, { quiet = false } = {}) => {
      const currentRequest = beginCheck(server.id);
      try {
        const result = await refreshMcpServerTools(server.id);
        if (!mounted.current || !currentRequest()) return;
        const probe = {
          ok: result.ok,
          toolCount: result.tool_count,
          error: result.error,
          signInRequired: result.sign_in_required,
          checkedAt: Date.now(),
        };
        if (server.use_oauth && probeRequiresSignIn(probe)) {
          resetConnection(server.id);
          setAuthState((current) => ({ ...current, [server.id]: "signed_out" }));
          void reload();
        } else {
          recordProbe(server.id, probe);
          if (result.ok) void loadTools(server.id);
        }
        if (!quiet && !result.ok) {
          toast.error(`${server.display_name} · ${t("settings.connectors.failed")}`, {
            description: result.error ?? undefined,
          });
        }
      } catch (error) {
        if (!mounted.current || !currentRequest()) return;
        recordProbe(server.id, {
          ok: false,
          toolCount: 0,
          error: errorText(error),
          signInRequired: false,
          checkedAt: Date.now(),
        });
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
        resetConnection(serverId);
        recordProbe(serverId, {
          ok: true,
          toolCount: result.toolCount ?? 0,
          error: null,
          checkedAt: Date.now(),
        });
        const rows = await reload();
        const server = rows?.find((row) => row.id === serverId);
        if (!server || !mounted.current) return;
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
      if (mounted.current) await reload();
      if (result.cancelled) return;
      if (mounted.current && stillThere()) setConnectError(result.error);
      if (result.error) toast.error(t("settings.connectors.failed"), { description: result.error });
    },
    [loadTools, recordProbe, reload, resetConnection, t],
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

  useLayoutEffect(() => {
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
      resetConnection(server.id);
      setServers((current) => current.filter((row) => row.id !== server.id));
      if (view.kind === "detail" && view.serverId === server.id) setView({ kind: "list" });
    });
  }

  function openServer(server: McpServerConfig) {
    setView({ kind: "detail", serverId: server.id, fromGoogle: view.kind === "google" });
    if (tools[server.id] === undefined && (!server.use_oauth || authState[server.id] === "signed_in")) {
      void loadTools(server.id);
    }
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
        resetConnection(updated.id);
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
            {t("common.delete")}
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
      <div ref={topRef} className="max-sm:-mx-6">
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
                resetConnection(server.id);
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
      <div ref={topRef} className="max-sm:-mx-6">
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
      const signInKey = signInKeyFor(signIn.states, server.id);
      return (
        <div ref={topRef} className="max-sm:-mx-6">
          <ConnectorDetail
            key={server.id}
            fromGoogle={view.fromGoogle}
            server={server}
            entry={entry}
            status={statusFor(server)}
            authState={authState[server.id]}
            tools={server.use_oauth && authState[server.id] !== "signed_in" ? null : tools[server.id] ?? null}
            toolsLoading={toolsLoading.has(server.id)}
            toolsFailed={toolsFailed.has(server.id)}
            busy={busyIds.has(server.id)}
            checking={checking.has(server.id)}
            signIn={signIn.states[signInKey]}
            signInPrompted={signInPrompt === server.id}
            onBack={() => {
              signIn.dismiss(server.id);
              setSignInPrompt(null);
              setView(view.fromGoogle ? { kind: "google" } : { kind: "list" });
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
            onReopen={() => signIn.reopen(signInKey)}
            onCancelSignIn={() => void signIn.cancel(signInKey)}
          />
          {deleteDialog}
        </div>
      );
    }
  }

  const matches = listed.filter((server) => matchesConnector(server, entryFor(server), query));
  const checkable = matches.filter((server) =>
    server.is_enabled && (!server.use_oauth ||
      (server.oauth_flow === "web" && authState[server.id] === "signed_in")),
  );
  const checkingAny = checkable.some((server) => checking.has(server.id));

  return (
    <div
      ref={topRef}
      className="@container flex max-w-[calc(760px*var(--ui-space-scale,1))] shrink-0 flex-col gap-6 pb-8 max-sm:-mx-6"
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
      <header data-settings-label={t("settings.tabs.connectors")} className="flex flex-col gap-1 pe-8">
        <h1 className="text-xl font-semibold font-heading">{t("settings.tabs.connectors")}</h1>
        <p className="text-sm leading-relaxed text-muted-foreground">{t("settings.connectors.intro")}</p>
      </header>
      <RemoteToolsPausedNotice />
      <div className="flex flex-wrap items-center gap-2.5 @max-[460px]:flex-col @max-[460px]:items-stretch">
        <ConnectorSearch value={query} onChange={setQuery} label={t("settings.connectors.searchConnectors")} />
        <Button
          type="button" variant="outline" className="h-9" data-connector-tile="custom"
          onClick={() => {
            setConnectError(null);
            setView({ kind: "connect", entryId: null });
          }}
        >
          <PlusIcon className="size-4" />
          {t("settings.connectors.custom")}
        </Button>
      </div>
      {matches.length > 0 && (
        <section className="flex flex-col gap-2" data-settings-label={t("settings.connectors.yours")}>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="flex items-center gap-2 text-base font-semibold font-heading">
              {t("settings.connectors.yours")}
            </h2>
            {checkable.length > 0 && (
              <Button
                type="button" variant="ghost" size="sm"
                className="h-7 px-2 text-xs text-muted-foreground hover:text-foreground"
                disabled={checkingAny}
                onClick={() => checkable.forEach((server) => void check(server, { quiet: true }))}
              >
                {checkingAny ? <Spinner className="size-3.5" /> : <HugeiconsIcon icon={Refresh01Icon} className="size-3.5" />}
                {checkingAny ? t("settings.apiKeys.decisionApi.checking") : t("settings.connectors.checkAll")}
              </Button>
            )}
          </div>
          <div className="divide-y divide-border/60 rounded-2xl border border-border/80">
            {matches.map((server) => {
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
                  signingIn={signingIn(server.id)}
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
            })}
          </div>
        </section>
      )}
      {catalogLoading || !loaded ? (
        <div role="status" className="flex items-center gap-2 py-6 text-sm text-muted-foreground">
          <Spinner className="size-4" /> {t("common.loading")}
        </div>
      ) : catalogError ? (
        <div className="flex flex-col items-start gap-2">
          <ConnectorError>{catalogError}</ConnectorError>
          <Button type="button" size="sm" variant="outline" onClick={loadCatalog}>{t("desktopStartup.retry")}</Button>
        </div>
      ) : (
        <ConnectorGallery
          catalog={catalog}
          addedIds={addedIds}
          query={query}
          hasSavedResults={matches.length > 0}
          onPick={pick}
          onGoogle={() => {
            setConnectError(null);
            setView({ kind: "google" });
          }}
        />
      )}
      {deleteDialog}
    </div>
  );
}
