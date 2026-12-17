// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { openExternalLink } from "@/lib/open-link";
import { useT } from "@/i18n";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Spinner } from "@/components/ui/spinner";
import { ConnectionStatusLine } from "@/features/chat";
import type { McpServerConfig } from "@/features/chat";
import { SettingsSection } from "@/features/settings";
import { useRef, useState } from "react";
import type { ConnectorAuthState, ConnectorEntry, WorkspaceProvider } from "./api";
import { CheckIcon, ChevronDownIcon, ChevronRightIcon, FileUpIcon } from "lucide-react";
import { SecretInput, SignInWaiting } from "./connector-connect";
import { ConnectorError, ConnectorLogo, CopyField, FieldRow, SetupStep, SubpageHeader } from "./connector-layout";
import { type ConnectorStatus, googleDesktopCallback, googlePersonalSetup, microsoftClientId, parseGoogleClient, WORKSPACES } from "./connector-model";
import { connectorCallbackUrl, type useConnectorSignIn } from "./use-connector-sign-in";

const ENABLE_APIS_URL =
  "https://console.cloud.google.com/flows/enableapi?apiid=gmail.googleapis.com,gmailmcp.googleapis.com,drive.googleapis.com,drivemcp.googleapis.com,calendar-json.googleapis.com,calendarmcp.googleapis.com,sheets.googleapis.com,sheetsmcp.googleapis.com,docs.googleapis.com,docsmcp.googleapis.com,slides.googleapis.com,slidesmcp.googleapis.com";

export function Workspace({
  provider, busyIds, onEnabledChange,
  entries, servers, authState, statusFor, signIn, busy, error, onBack, onOpen, onChangeClient,
  onConnect, onSignIn,
}: {
  provider: WorkspaceProvider;
  busyIds: ReadonlySet<string>;
  onEnabledChange: (server: McpServerConfig, enabled: boolean) => void;
  entries: ConnectorEntry[];
  servers: Map<string, McpServerConfig>;
  authState: Record<string, ConnectorAuthState>;
  statusFor: (server: McpServerConfig) => ConnectorStatus;
  signIn: Pick<ReturnType<typeof useConnectorSignIn>, "states" | "reopen" | "cancel">;
  busy: boolean;
  error: string | null;
  onBack: () => void;
  onOpen: (server: McpServerConfig) => void;
  onChangeClient: (previous: string, id: string, secret: string) => Promise<boolean>;
  onConnect: (entry: ConnectorEntry, clientId: string, clientSecret: string) => void;
  onSignIn: (server: McpServerConfig) => void;
}) {
  const t = useT();
  const workspace = WORKSPACES.find((item) => item.provider === provider)!;
  const google = provider === "google";
  const callbackUrl = connectorCallbackUrl();
  const desktop = googleDesktopCallback(callbackUrl);
  const openLabel = t("shell.search.footer.open");
  const saved = [...servers.values()].find((server) => server.oauth_client_id);
  const needsClient = entries.some((entry) => entry.needs_client);
  const [editingSaved, setEditing] = useState(false);
  const editing = !saved || editingSaved;
  const [manualGoogle, setManualGoogle] = useState(false);
  const [webMicrosoft, setWebMicrosoft] = useState(false);
  const needsSecret = google || webMicrosoft;
  const [clientId, setClientId] = useState("");
  const [clientSecret, setClientSecret] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const [importError, setImportError] = useState(false);
  const [imported, setImported] = useState(false);
  const [reading, setReading] = useState(false);
  const clearImport = () => {
    setImported(false);
    setImportError(false);
  };
  async function importGoogle(source: File | string) {
    if (busy || reading) return;
    setReading(true);
    clearImport();
    setClientId("");
    setClientSecret("");
    try {
      const text = typeof source === "string" ? source : source.size <= 64 * 1024 ? await source.text() : "";
      const client = parseGoogleClient(text, desktop, callbackUrl);
      if (!client) {
        setImportError(true);
        return;
      }
      setClientId(client.id);
      setClientSecret(client.secret);
      setImported(true);
      setManualGoogle(false);
    } catch {
      setImportError(true);
    } finally {
      setReading(false);
    }
  }

  const ready =
    !needsClient ||
    (!reading &&
      !importError &&
      (editing
        ? Boolean(clientId.trim() && (!needsSecret || clientSecret.trim()))
        : !google || Boolean(saved.has_oauth_client_secret)));
  const connected = [...servers.values()].filter((row) => authState[row.id] === "signed_in").length;

  return (
    <div className="@container -mt-3 flex shrink-0 flex-col gap-5" data-workspace={provider} data-google-workspace={google ? "" : undefined}>
      <SubpageHeader onBack={onBack} />
      <div className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-col gap-5 pb-6">
        <div className="flex items-center gap-3.5">
          <span className="flex size-12 shrink-0 items-center justify-center rounded-2xl border border-border/70 bg-muted/40">
            <ConnectorLogo connectorId={workspace.id} name={workspace.name} className="size-6" />
          </span>
          <div className="flex min-w-0 flex-col gap-1">
            <h1 className="text-xl font-semibold font-heading">{workspace.name}</h1>
            {connected > 0 && (
              <p className="text-sm text-muted-foreground">
                {t("settings.connectors.connected")} · {connected}/{entries.length}
              </p>
            )}
          </div>
        </div>

        {needsClient && (
          editing ? (
            <section
              className="rounded-2xl border border-border/80 px-5 @max-[420px]:px-3.5"
              onDragOver={google ? (event) => event.preventDefault() : undefined}
              onDrop={google ? (event) => {
                event.preventDefault();
                const file = event.dataTransfer.files[0];
                if (file) void importGoogle(file);
              } : undefined}
              onPaste={google ? (event) => {
                const text = event.clipboardData.getData("text").trim();
                if (!text.startsWith("{")) return;
                event.preventDefault();
                void importGoogle(text);
              } : undefined}
            >
              <ol className="flex flex-col divide-y divide-border/60">
                {google && (
                  <SetupStep
                    n={1}
                    title={t("settings.connectors.personal")}
                    link={{ label: "Google Cloud", url: googlePersonalSetup(desktop) }}
                  >
                    {desktop ? t("settings.connectors.desktopClient") : t("settings.connectors.client")}
                    {!desktop && <CopyField id="google-redirect" value={callbackUrl} />}
                    {!desktop && new URL(callbackUrl).hostname.endsWith(".trycloudflare.com") && (
                      <p>{t("settings.connectors.temporaryRedirect", { provider: workspace.name })}</p>
                    )}
                    <p>{t("settings.connectors.personalAccount")}</p>
                  </SetupStep>
                )}
                <SetupStep n={google ? 2 : undefined} title={needsSecret ? t("settings.connectors.paste") : "Application (client) ID"}>
                  {!google && (
                    <p>
                      {t("settings.connectors.microsoftTenant")}{" "}
                      <button
                        type="button" className="font-medium text-foreground hover:underline"
                        onClick={() => openExternalLink("https://learn.microsoft.com/entra/identity-platform/quickstart-create-new-tenant#use-an-existing-microsoft-entra-tenant")}
                      >
                        Microsoft Learn ↗
                      </button>
                    </p>
                  )}
                  {webMicrosoft && (
                    <>
                      <p>{t("settings.connectors.microsoftWeb")}</p>
                      <CopyField id="microsoft-redirect" value={callbackUrl} />
                      {new URL(callbackUrl).hostname.endsWith(".trycloudflare.com") && (
                        <p>{t("settings.connectors.temporaryRedirect", { provider: workspace.name })}</p>
                      )}
                    </>
                  )}
                  {google && (
                    <>
                      <input
                        ref={fileInput}
                        type="file"
                        accept=".json,application/json"
                        hidden
                        onChange={(event) => {
                          const file = event.target.files?.[0];
                          event.target.value = "";
                          if (file) void importGoogle(file);
                        }}
                      />
                      <div className="flex flex-wrap items-center gap-2">
                        {!imported && !manualGoogle && (
                          <Input
                            type="password" autoComplete="off" disabled={busy || reading}
                            aria-label={t("settings.connectors.pasteClientJson")}
                            placeholder={t("settings.connectors.pasteClientJson")}
                            className="h-9 min-w-36 flex-1 text-xs md:text-xs"
                            value=""
                            onChange={(event) => {
                              if (event.target.value) void importGoogle(event.target.value);
                            }}
                          />
                        )}
                        <Button
                          type="button" size="sm" variant="outline"
                          disabled={busy || reading}
                          onClick={() => fileInput.current?.click()}
                        >
                          {reading ? (
                            <Spinner className="size-4" />
                          ) : imported ? (
                            <CheckIcon className="size-4 text-emerald-600 dark:text-emerald-400" />
                          ) : (
                            <FileUpIcon className="size-4" />
                          )}
                          {t("settings.connectors.importClient")}
                        </Button>
                      </div>
                      <button
                        type="button" className="self-start font-medium text-foreground hover:underline"
                        disabled={busy || reading} aria-expanded={manualGoogle}
                        onClick={() => setManualGoogle(!manualGoogle)}
                      >
                        {manualGoogle ? t("common.cancel") : t("settings.connectors.manualClient")}
                      </button>
                      {importError && <ConnectorError>{t("settings.connectors.invalidClient")}</ConnectorError>}
                    </>
                  )}
                  {(!google || manualGoogle) && (
                    <fieldset
                      disabled={busy || reading}
                      className={needsSecret ? "mt-1 grid min-w-0 grid-cols-1 gap-3 text-foreground @min-[570px]:grid-cols-2" : "text-foreground"}
                    >
                      <div className="flex min-w-0 flex-col gap-2">
                        <label className={needsSecret ? "text-sm font-medium" : "sr-only"} htmlFor={`${provider}-client-id`}>
                          {google ? "Client ID" : "Application (client) ID"}
                        </label>
                        <Input
                          id={`${provider}-client-id`}
                          value={clientId}
                          spellCheck={false}
                          placeholder={google ? "1234-abc.apps.googleusercontent.com" : undefined}
                          autoComplete="off"
                          onChange={(event) => {
                            clearImport();
                            setClientId(google ? event.target.value : microsoftClientId(event.target.value));
                          }}
                          className="h-10 font-mono text-xs md:text-xs"
                        />
                      </div>
                      {needsSecret && (
                        <FieldRow stacked id={`${provider}-client-secret`} label={t("settings.connectors.secret")}>
                          <SecretInput
                            id={`${provider}-client-secret`}
                            value={clientSecret}
                            onChange={(value) => {
                              clearImport();
                              setClientSecret(value);
                            }}
                          />
                        </FieldRow>
                      )}
                    </fieldset>
                  )}
                  {!google && (
                    <div className="flex flex-wrap items-baseline justify-between gap-2">
                      <details className="group/help min-w-0">
                        <summary className="flex cursor-pointer items-center gap-1 font-medium text-foreground hover:underline">
                          <ChevronDownIcon className="size-4 -rotate-90 group-open/help:rotate-0 rtl:rotate-90" />
                          {t("settings.connectors.microsoftRegister")}
                        </summary>
                        {!webMicrosoft && <p className="mt-2">{entries[0]?.client_hint}</p>}
                        <Button
                          type="button" size="sm" variant="outline" className="mt-2"
                          onClick={() => openExternalLink("https://portal.azure.com/#view/Microsoft_AAD_RegisteredApps/CreateApplicationBlade")}
                        >
                          Microsoft Entra ↗
                        </Button>
                      </details>
                      <button
                        type="button" className="font-medium hover:underline"
                        disabled={busy}
                        onClick={() => {
                          setWebMicrosoft(!webMicrosoft);
                          setClientSecret("");
                        }}
                      >
                        {webMicrosoft ? t("settings.connectors.microsoftDevice") : t("settings.connectors.microsoftWebSwitch")}
                      </button>
                    </div>
                  )}
                  {saved && (
                    <p className="text-amber-700 dark:text-amber-400">{t("settings.connectors.workspaceChange", { provider: workspace.name })}</p>
                  )}
                </SetupStep>
              </ol>
              {google && (
                <details className="group/help border-t border-border/60 py-3 text-sm">
                  <summary className="flex cursor-pointer items-center gap-2 rounded-sm text-xs font-medium text-muted-foreground hover:text-foreground">
                    <ChevronDownIcon className="size-4 -rotate-90 group-open/help:rotate-0 rtl:rotate-90" />
                    {t("settings.chat.groups.advanced.title")}
                  </summary>
                  <ol className="flex flex-col">
                    <SetupStep
                      n={1}
                      title={t("settings.connectors.project")}
                      link={{ label: "Google Cloud", url: "https://console.cloud.google.com/projectcreate" }}
                    />
                    <SetupStep n={2} title={t("settings.connectors.apis")} link={{ label: openLabel, url: ENABLE_APIS_URL }}>
                      Gmail · Drive · Calendar · Sheets · Docs · Slides
                    </SetupStep>
                    <SetupStep
                      n={3}
                      title={t("settings.connectors.consent")}
                      link={{ label: openLabel, url: "https://console.cloud.google.com/auth/branding" }}
                    >
                      {t("settings.connectors.testUser")}
                    </SetupStep>
                    <SetupStep
                      n={4}
                      title={t("settings.connectors.client")}
                      link={{ label: openLabel, url: "https://console.cloud.google.com/auth/clients" }}
                    >
                      <CopyField id="google-web-redirect" value={callbackUrl} />
                    </SetupStep>
                  </ol>
                </details>
              )}
              {saved && (
                <div className="flex justify-end gap-2 pb-4">
                  <Button
                    type="button" size="sm" variant="ghost"
                    disabled={busy || reading}
                    onClick={() => {
                      setClientId(saved.oauth_client_id ?? "");
                      setClientSecret("");
                      clearImport();
                      setEditing(false);
                    }}
                  >
                    {t("common.cancel")}
                  </Button>
                  <Button
                    type="button" size="sm"
                    disabled={busy || !ready}
                    onClick={async () => {
                      if (
                        saved.oauth_client_id &&
                        (await onChangeClient(saved.oauth_client_id, clientId.trim(), clientSecret))
                      ) {
                        setClientSecret("");
                        setImported(false);
                        setEditing(false);
                      }
                    }}
                  >
                    {t("common.save")}
                  </Button>
                </div>
              )}
            </section>
          ) : (
            <FieldRow label={google ? "Google OAuth" : "Microsoft OAuth"} description={saved?.oauth_client_id ?? ""}>
              <div className="flex justify-end">
                <Button
                  type="button" size="sm" variant="outline"
                  disabled={busy}
                  onClick={() => {
                    setClientId(saved.oauth_client_id ?? "");
                    setClientSecret("");
                    setManualGoogle(false);
                    setWebMicrosoft(!google && Boolean(saved.has_oauth_client_secret));
                    setEditing(true);
                  }}
                >
                  {t("settings.resources.storage.changeAction")}
                </Button>
              </div>
            </FieldRow>
          )
        )}

        {google && needsClient && !editing && connected < entries.length && (
          <p className="text-sm text-muted-foreground">{t("settings.connectors.personalAccount")}</p>
        )}

        {error && <ConnectorError>{error}</ConnectorError>}

        <SettingsSection title={t("settings.connectors.apps")}>
          <div className="flex flex-col divide-y divide-border/50">
            {entries.map((entry) => {
              const server = servers.get(entry.id);
              const newKey = `new:${entry.id}`;
              const key = signIn.states[newKey] || !server ? newKey : server.id;
              const pending = signIn.states[key];
              const waiting = pending && pending.status !== "failed";
              const needsSignIn = server && authState[server.id] !== "signed_in";
              const status: ConnectorStatus | null = server && !server.is_enabled && !needsSignIn
                ? { tone: "muted", label: t("settings.mcp.status.off") }
                : server ? statusFor(server) : null;
              return (
                <div key={entry.id} className="flex flex-wrap items-center gap-3 py-3" data-workspace-app={entry.id} data-google-app={google ? entry.id : undefined}>
                  <button
                    type="button"
                    disabled={!server}
                    onClick={() => server && onOpen(server)}
                    className="flex min-w-0 flex-1 basis-40 items-center gap-3 rounded-md text-start focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                  >
                    <ConnectorLogo connectorId={entry.id} name={entry.name} />
                    <div className="flex min-w-0 flex-col gap-0.5">
                      <span className="text-sm font-medium">{entry.name}</span>
                      {status && !waiting ? (
                        <ConnectionStatusLine status={status} />
                      ) : (
                        <span className="text-xs leading-relaxed text-muted-foreground">{entry.description}</span>
                      )}
                    </div>
                  </button>
                  {waiting ? (
                    <div className="w-full">
                      <SignInWaiting
                        name={entry.name} state={pending}
                        onReopen={() => signIn.reopen(key)} onCancel={() => void signIn.cancel(key)}
                      />
                    </div>
                  ) : server ? (
                    needsSignIn ? (
                      <Button type="button" size="sm" variant="outline" disabled={busy || Boolean(needsClient && editingSaved)} onClick={() => onSignIn(server)}>
                        {t("settings.connectors.signIn")}
                      </Button>
                    ) : (
                      <div className="flex items-center gap-2">
                        <Switch
                          aria-label={entry.name}
                          checked={server.is_enabled}
                          disabled={busy || busyIds.has(server.id)}
                          onCheckedChange={(enabled) => onEnabledChange(server, enabled)}
                        />
                        <Button type="button" variant="ghost" size="icon-sm" aria-label={entry.name} onClick={() => onOpen(server)}>
                          <ChevronRightIcon className="size-4 rtl:rotate-180" />
                        </Button>
                      </div>
                    )
                  ) : (
                    <Button
                      type="button" size="sm" variant="outline"
                      disabled={busy || !ready || Boolean(needsClient && saved && editing)}
                      title={ready ? undefined : t("settings.connectors.paste")}
                      onClick={() =>
                        onConnect(
                          entry,
                          !needsClient ? "" : editing ? clientId.trim() : (saved.oauth_client_id ?? ""),
                          needsClient && editing ? clientSecret : "",
                        )
                      }
                      data-workspace-connect={entry.id} data-google-connect={google ? entry.id : undefined}
                    >
                      {t("settings.connectors.connect")}
                    </Button>
                  )}
                </div>
              );
            })}
          </div>
        </SettingsSection>
      </div>
    </div>
  );
}
