// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
import {
  createMcpServer,
  deleteMcpServer,
  listMcpServerTools,
  listMcpServers,
  type McpServerConfig,
  type McpServerToolInfo,
  refreshMcpServerTools,
  testMcpServer,
  updateMcpServer,
} from "@/features/chat/api/mcp-servers-api";
import { subscribeToMcpServerMutationSettlements } from "@/features/chat/api/mcp-server-mutation-tracker";
import { SettingsSection } from "@/features/settings/components/settings-section";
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
} from "./api";
import { type ConnectValues, ConnectorConnect } from "./connector-connect";
import { ConnectorDetail } from "./connector-detail";
import { ConnectorGallery } from "./connector-gallery";
import {
  type ConnectorProbe,
  connectorForServer,
  connectorStatus,
  isRemoteServer,
  serverHost,
  tokenHeaders,
} from "./connector-model";
import { ConnectorRow } from "./connector-row";
import { useConnectorsDeepLink } from "./deep-link-store";
import { GoogleWorkspace } from "./google-workspace";
import { connectorCallbackUrl, type SignInResult, useConnectorSignIn } from "./use-connector-sign-in";

type View =
  | { kind: "list" }
  | { kind: "connect"; entryId: string | null; editId?: string }
  | { kind: "detail"; serverId: string }
  | { kind: "google" };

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
  const [toolsError, setToolsError] = useState<Record<string, string>>({});
  const newServers = useRef(new Set<string>());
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

  const reload = useCallback(async (minimumMutationEpoch?: number) => {
    try {
      const [rows, states] = await Promise.all([
        listMcpServers(
          minimumMutationEpoch === undefined
            ? {}
            : { waitForPendingMutations: false, minimumMutationEpoch },
        ),
        listConnectorAuthState().catch(() => null),
      ]);
      if (!mounted.current) return;
      setServers(rows);
      if (states) setAuthState(states);
      setLoaded(true);
    } catch (error) {
      if (!mounted.current) return;
      setLoaded(true);
      toast.error("Couldn't load connectors", { description: errorText(error) });
    }
  }, []);

  useEffect(() => {
    void reload();
    listConnectorCatalog()
      .then((entries) => mounted.current && setCatalog(entries))
      .catch((error) => toast.error("Couldn't load the connector list", { description: errorText(error) }))
      .finally(() => mounted.current && setCatalogLoading(false));
    return subscribeToMcpServerMutationSettlements((epoch) => void reload(epoch));
  }, [reload]);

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
    try {
      const list = await listMcpServerTools(serverId);
      if (mounted.current) setTools((current) => ({ ...current, [serverId]: list }));
    } catch (error) {
      if (!mounted.current) return;
      setTools((current) => ({ ...current, [serverId]: null }));
      setToolsError((current) => ({ ...current, [serverId]: errorText(error) }));
    } finally {
      if (mounted.current) setFlag(setToolsLoading, serverId, false);
    }
  }, []);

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
          toast.error(`${server.display_name} didn't connect`, {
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
    [loadTools, recordProbe],
  );

  const onSignInFinished = useCallback(
    async (result: SignInResult) => {
      const serverId = result.serverId;
      const isNew = serverId !== null && newServers.current.has(serverId);
      if (serverId) newServers.current.delete(serverId);
      if (result.ok && serverId) {
        recordProbe(serverId, {
          ok: true,
          toolCount: result.toolCount ?? 0,
          error: null,
          checkedAt: Date.now(),
        });
        await reload();
        const server = await listMcpServers().then((rows) => rows.find((row) => row.id === serverId));
        toast.success(`${server?.display_name ?? "Connector"} is connected`, {
          description:
            result.toolCount === null
              ? undefined
              : `${result.toolCount} ${result.toolCount === 1 ? "tool" : "tools"} ready for chat.`,
        });
        void loadTools(serverId);
        if (mounted.current) {
          setConnectError(null);
          if (viewRef.current.kind !== "google") setView({ kind: "detail", serverId });
        }
        return;
      }
      if (isNew && serverId) {
        await deleteMcpServer(serverId).catch(() => undefined);
        await reload();
      } else {
        await reload();
      }
      if (result.cancelled) return;
      if (mounted.current) setConnectError(result.error);
      if (result.error) toast.error("Sign-in didn't finish", { description: result.error });
    },
    [loadTools, recordProbe, reload],
  );

  const signIn = useConnectorSignIn((result) => void onSignInFinished(result));

  useEffect(() => {
    if (!loaded) return;
    for (const server of listed) {
      if (!server.is_enabled || autoChecked.current.has(server.id) || probes[server.id]) continue;
      if (server.use_oauth && authState[server.id] !== "signed_in") continue;
      autoChecked.current.add(server.id);
      void check(server, { quiet: true });
    }
  }, [loaded, listed, authState, probes, check]);

  const deepLink = useConnectorsDeepLink((state) => state.serverId);
  useEffect(() => {
    if (!deepLink || !loaded) return;
    const { serverId, signIn: wantsSignIn } = useConnectorsDeepLink.getState().consume();
    const server = listed.find((row) => row.id === serverId);
    if (!server) return;
    setView({ kind: "detail", serverId: server.id });
    void loadTools(server.id);
    if (wantsSignIn && server.use_oauth) void signIn.start(server.id);
  }, [deepLink, loaded, listed, loadTools, signIn]);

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
      toast.error("Something went wrong", { description: errorText(error) });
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
      toast.success(`Signed out of ${server.display_name}`);
    });
  }

  async function remove(server: McpServerConfig) {
    await withBusy(server.id, async () => {
      if (signIn.states[server.id]) await signIn.cancel(server.id);
      await deleteMcpServer(server.id);
      recordProbe(server.id, null);
      setServers((current) => current.filter((row) => row.id !== server.id));
      if (view.kind === "detail" && view.serverId === server.id) setView({ kind: "list" });
      toast.success(`Removed ${server.display_name}`);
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
      const keepToken = auth === "token" && !headers;
      const save = async () => {
        const updated = await updateMcpServer(editing.id, {
          displayName: name,
          url,
          useOauth: auth === "oauth",
          oauthFlow: auth === "oauth" ? "web" : null,
          oauthClientId: auth === "oauth" ? clientId : null,
          ...(clientSecret ? { oauthClientSecret: clientSecret } : {}),
          ...(keepToken ? {} : { headers: headers ?? null }),
        });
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
          Boolean(clientSecret) ||
          authState[editing.id] !== "signed_in");
      if (signInChanged) {
        setView({ kind: "detail", serverId: editing.id });
        void signIn.start(editing.id, { create: async () => (await save()).id });
        return;
      }
      setConnectBusy(true);
      try {
        const updated = await save();
        setView({ kind: "detail", serverId: updated.id });
        await reload();
        if (updated.is_enabled) void check(updated);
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
      isEnabled: true,
      useOauth: auth === "oauth",
      oauthFlow: auth === "oauth" ? ("web" as const) : null,
      connectorId: entry?.id ?? null,
      headers,
      oauthClientId: auth === "oauth" ? clientId : null,
      oauthClientSecret: auth === "oauth" ? clientSecret : undefined,
    };

    if (auth === "oauth") {
      const key = `new:${entry?.id ?? "custom"}`;
      void signIn.start(key, {
        create: async () => {
          const created = await createMcpServer(payload);
          newServers.current.add(created.id);
          setServers((current) => [...current, created]);
          return created.id;
        },
      });
      return;
    }

    setConnectBusy(true);
    try {
      const probe = await testMcpServer({ url, headers });
      if (!probe.ok) {
        setConnectError(probe.error ?? `${name} did not answer.`);
        return;
      }
      const created = await createMcpServer(payload);
      setServers((current) => [...current, created]);
      recordProbe(created.id, {
        ok: true,
        toolCount: probe.tool_count,
        error: null,
        checkedAt: Date.now(),
      });
      toast.success(`${name} is connected`, {
        description: `${probe.tool_count} ${probe.tool_count === 1 ? "tool" : "tools"} ready for chat.`,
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
    connectorStatus(server, {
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
          <AlertDialogTitle>Remove {pendingDelete?.display_name ?? "connector"}?</AlertDialogTitle>
          <AlertDialogDescription>
            {pendingDelete?.use_oauth
              ? "This signs you out and removes the connector. Chats can no longer use its tools."
              : "This removes the connector and its saved token. Chats can no longer use its tools."}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>Cancel</AlertDialogCancel>
          <AlertDialogAction
            variant="destructive"
            onClick={() => {
              const server = pendingDelete;
              setPendingDelete(null);
              if (server) void remove(server);
            }}
          >
            Remove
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
          signIn={(key) => signIn.states[key]}
          busy={connectBusy}
          error={connectError}
          onBack={() => {
            setConnectError(null);
            setView({ kind: "list" });
          }}
          onOpen={openServer}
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
          onSignIn={(server) => void signIn.start(server.id, { fresh: authState[server.id] === "expired" })}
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
            toolsError={toolsError[server.id] ?? null}
            busy={busyIds.has(server.id)}
            checking={checking.has(server.id)}
            signIn={signIn.states[server.id]}
            onBack={() => {
              signIn.dismiss(server.id);
              setView({ kind: "list" });
            }}
            onEnabledChange={(enabled) => void setEnabled(server, enabled)}
            onSignIn={(fresh) => void signIn.start(server.id, { fresh })}
            onSignOut={() => void signOut(server)}
            onCheck={() => void check(server)}
            onEdit={() => {
              setConnectError(null);
              setView({ kind: "connect", entryId: entry?.id ?? null, editId: entry ? undefined : server.id });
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
      <header className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-wrap items-start justify-between gap-3 pe-10">
        <div className="flex min-w-0 flex-col gap-1">
          <h1 className="text-xl font-semibold font-heading">Connectors</h1>
          <p className="text-xs text-muted-foreground">
            Let chat use your apps and data. Turn a connector on for a chat from the MCP menu.
          </p>
        </div>
      </header>

      <div className="max-w-[calc(760px*var(--ui-space-scale,1))]">
        <SettingsSection
          title="Your connectors"
          description={`${listed.length} ${listed.length === 1 ? "connector" : "connectors"} · ${toolTotal} ${toolTotal === 1 ? "tool" : "tools"} on`}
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
                    if (server.use_oauth && authState[server.id] !== "signed_in") continue;
                    void check(server, { quiet: true });
                  }
                }}
                title="Check every connector now"
              >
                {checkingAny ? (
                  <Spinner className="size-3.5" data-icon="inline-start" />
                ) : (
                  <HugeiconsIcon icon={Refresh01Icon} data-icon="inline-start" />
                )}
                {checkingAny ? "Checking" : "Check all"}
              </Button>
            ) : undefined
          }
        >
          {listed.length === 0 ? (
            <div className="py-3">
              <div className="flex min-w-0 flex-col gap-0.5">
                <span className="text-sm font-medium text-foreground">No connectors yet</span>
                <span className="text-xs leading-snug text-muted-foreground">
                  {loaded ? "Pick one below." : "Loading your connectors"}
                </span>
              </div>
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
                    void signIn.start(server.id, { fresh: authState[server.id] === "expired" });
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
