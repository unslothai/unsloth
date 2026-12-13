// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { ConnectionStatusLine } from "@/features/chat";
import type { McpServerConfig } from "@/features/chat";
import { SettingsSection } from "@/features/settings";
import { isTauri } from "@/lib/api-base";
import { googlePersonalSetup, parseGoogleClient } from "./google-client";
import { openExternalLink } from "@/lib/open-link";
import { ArrowUpRight01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useRef, useState } from "react";
import type { ConnectorAuthState, ConnectorEntry } from "./api";
import { CopyField, FieldRow, SubpageHeader } from "./connector-layout";
import { ConnectorLogo } from "./connector-logo";
import type { ConnectorStatus } from "./connector-model";
import type { SignInState } from "./use-connector-sign-in";

export const GOOGLE_WORKSPACE_ID = "google-workspace";

const ENABLE_APIS_URL =
  "https://console.cloud.google.com/flows/enableapi?apiid=gmail.googleapis.com,gmailmcp.googleapis.com,drive.googleapis.com,drivemcp.googleapis.com,calendar-json.googleapis.com,calendarmcp.googleapis.com,sheets.googleapis.com,sheetsmcp.googleapis.com,docs.googleapis.com,docsmcp.googleapis.com,slides.googleapis.com,slidesmcp.googleapis.com";

function Step({
  n,
  title,
  children,
  link,
}: {
  n: number;
  title: string;
  children?: ReactNode;
  link?: { label: string; url: string };
}) {
  return (
    <li className="flex gap-3 py-2">
      <span className="flex size-5 shrink-0 items-center justify-center rounded-full bg-muted text-ui-11 font-medium text-muted-foreground">
        {n}
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-1">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <span className="text-sm font-medium">{title}</span>
          {link ? (
            <button
              type="button"
              onClick={() => openExternalLink(link.url)}
              className="inline-flex items-center gap-0.5 rounded-sm text-xs text-control-accent underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            >
              {link.label}
              <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
            </button>
          ) : null}
        </div>
        {children ? <div className="text-xs leading-snug text-muted-foreground">{children}</div> : null}
      </div>
    </li>
  );
}

export function GoogleWorkspace({
  entries,
  servers,
  callbackUrl,
  authState,
  statusFor,
  signIn,
  busy,
  error,
  onBack,
  onOpen,
  onChangeClient,
  onConnect,
  onSignIn,
  onReopen,
  onCancel,
}: {
  entries: ConnectorEntry[];
  servers: Map<string, McpServerConfig>;
  callbackUrl: string;
  authState: Record<string, ConnectorAuthState>;
  statusFor: (server: McpServerConfig) => ConnectorStatus;
  signIn: (key: string) => SignInState | undefined;
  busy: boolean;
  error: string | null;
  onBack: () => void;
  onOpen: (server: McpServerConfig) => void;
  onChangeClient: (previous: string, id: string, secret: string) => Promise<boolean>;
  onConnect: (entry: ConnectorEntry, clientId: string, clientSecret: string) => void;
  onSignIn: (server: McpServerConfig) => void;
  onReopen: (key: string) => void;
  onCancel: (key: string) => void;
}) {
  const t = useT();
  const saved = [...servers.values()].find((server) => server.oauth_client_id);
  const needsClient = entries.some((entry) => entry.needs_client);
  const [editingSaved, setEditing] = useState(false);
  const editing = !saved || editingSaved;
  const [clientId, setClientId] = useState("");
  const [clientSecret, setClientSecret] = useState("");
  const fileInput = useRef<HTMLInputElement>(null);
  const [importError, setImportError] = useState(false);
  const [reading, setReading] = useState(false);
  const ready = !needsClient || (!reading && !importError && (editing
    ? Boolean(clientId.trim() && clientSecret)
    : Boolean(saved.has_oauth_client_secret)));
  const connected = [...servers.values()].filter((row) => authState[row.id] === "signed_in").length;

  return (
    <div className="@container -mt-3 flex shrink-0 flex-col gap-2" data-google-workspace="">
      <SubpageHeader title="Google Workspace" onBack={onBack} />
      <div className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-col gap-4 pb-6">
        <div className="flex items-start gap-4 pt-2">
          <span className="flex size-11 shrink-0 items-center justify-center rounded-2xl border border-border/60 bg-background">
            <ConnectorLogo connectorId={GOOGLE_WORKSPACE_ID} name="Google Workspace" className="size-6" />
          </span>
          <div className="flex min-w-0 flex-col gap-1">
            <h1 className="text-xl font-semibold font-heading">Google Workspace</h1>
            <p className="text-sm text-muted-foreground">
              {t("settings.connectors.connected")} · {connected}/{entries.length}
            </p>
          </div>
        </div>

        {needsClient ? (
          editing ? (
            <SettingsSection
              title="Google Cloud · OAuth 2.0"
            >
              <ol className="flex flex-col">
                <Step
                  n={1}
                  title={t("settings.connectors.personal")}
                  link={{ label: "Google Cloud", url: googlePersonalSetup(isTauri) }}
                >
                  {isTauri ? "Desktop app · AI-powered agent" : t("settings.connectors.client")}
                  {!isTauri && <CopyField id="google-redirect" value={callbackUrl} />}
                </Step>
                <Step n={2} title={t("settings.connectors.paste")}>
                  <input
                    ref={fileInput}
                    type="file"
                    accept=".json,application/json"
                    hidden
                    onChange={async (event) => {
                      const file = event.target.files?.[0];
                      if (!file) return;
                      event.target.value = "";
                      setReading(true);
                      setClientId("");
                      setClientSecret("");
                      try {
                        const text = file.size <= 64 * 1024 ? await file.text() : "";
                        const client = parseGoogleClient(text, isTauri, callbackUrl);
                        setImportError(!client);
                        if (client) {
                          setClientId(client.id);
                          setClientSecret(client.secret);
                        }
                      } catch {
                        setImportError(true);
                      } finally {
                        setReading(false);
                      }
                    }}
                  />
                  <Button type="button" className="mt-1" size="sm" variant="outline"
                    disabled={busy || reading} onClick={() => fileInput.current?.click()}>
                    {t("settings.connectors.importClient")}
                  </Button>
                  {importError && <p role="alert" className="mt-2 text-destructive">
                    {t("settings.connectors.invalidClient")}
                  </p>}
                </Step>
              </ol>
              <FieldRow id="google-client-id" label="Client ID">
                <Input
                  id="google-client-id"
                  value={clientId}
                  spellCheck={false}
                  placeholder="1234-abc.apps.googleusercontent.com"
                  autoComplete="off"
                  disabled={busy || reading}
                  onChange={(event) => {
                    setImportError(false);
                    setClientId(event.target.value);
                  }}
                  className="h-9 font-mono text-sm"
                />
              </FieldRow>
              <FieldRow
                id="google-client-secret"
                label={t("settings.connectors.secret")}
                description={saved ? t("settings.connectors.googleChange") : undefined}
              >
                <Input
                  id="google-client-secret"
                  type="password"
                  autoComplete="off"
                  value={clientSecret}
                  disabled={busy || reading}
                  onChange={(event) => {
                    setImportError(false);
                    setClientSecret(event.target.value);
                  }}
                  className="h-9 text-sm"
                />
              </FieldRow>
              <details className="text-sm">
                <summary className="cursor-pointer">Google Cloud · Web OAuth 2.0</summary>
                <ol className="flex flex-col">
                  <Step
                    n={1}
                    title={t("settings.connectors.project")}
                    link={{ label: "Google Cloud", url: "https://console.cloud.google.com/projectcreate" }}
                  />
                  <Step
                    n={2}
                    title={t("settings.connectors.apis")}
                    link={{ label: t("shell.search.footer.open"), url: ENABLE_APIS_URL }}
                  >
                    Gmail · Drive · Calendar · Sheets · Docs · Slides
                  </Step>
                  <Step
                    n={3}
                    title={t("settings.connectors.consent")}
                    link={{ label: t("shell.search.footer.open"), url: "https://console.cloud.google.com/auth/branding" }}
                  >
                    Unsloth Studio · Google Auth Platform → Audience
                  </Step>
                  <Step
                    n={4}
                    title={t("settings.connectors.client")}
                    link={{ label: t("shell.search.footer.open"), url: "https://console.cloud.google.com/auth/clients" }}
                  >
                    <CopyField id="google-web-redirect" value={callbackUrl} />
                  </Step>
                </ol>
              </details>
              {saved ? (
                <div className="flex justify-end">
                  <Button type="button" size="sm" variant="ghost" disabled={busy || reading} onClick={() => {
                    setClientId(saved.oauth_client_id ?? "");
                    setClientSecret("");
                    setImportError(false);
                    setEditing(false);
                  }}>
                    {t("common.cancel")}
                  </Button>
                  <Button type="button" size="sm" disabled={busy || !ready} onClick={async () => {
                    if (saved.oauth_client_id && await onChangeClient(saved.oauth_client_id, clientId.trim(), clientSecret)) {
                      setClientSecret("");
                      setEditing(false);
                    }
                  }}>
                    {t("common.save")}
                  </Button>
                </div>
              ) : null}
            </SettingsSection>
          ) : (
            <FieldRow label="Google OAuth" description={saved?.oauth_client_id ?? ""}>
              <div className="flex justify-end">
                <Button type="button" size="sm" variant="outline" disabled={busy} onClick={() => {
                  setClientId(saved.oauth_client_id ?? "");
                  setClientSecret("");
                  setEditing(true);
                }}>
                  {t("settings.resources.storage.changeAction")}
                </Button>
              </div>
            </FieldRow>
          )
        ) : null}

        {needsClient && (editing || connected < entries.length) ? (
          <p className="text-sm text-muted-foreground">
            {t("settings.connectors.personalAccount")}
          </p>
        ) : null}

        {error ? (
          <p role="alert" className="text-xs leading-snug text-destructive" data-connector-error="">
            {error}
          </p>
        ) : null}

        <SettingsSection title={t("settings.connectors.apps")}>
          <div className="flex flex-col divide-y divide-border/50">
            {entries.map((entry) => {
              const server = servers.get(entry.id);
              const newKey = `new:${entry.id}`;
              const key = signIn(newKey) || !server ? newKey : server.id;
              const pending = signIn(key);
              const waiting = pending && pending.status !== "failed";
              const status = server ? statusFor(server) : null;
              const needsSignIn = server && authState[server.id] !== "signed_in";
              return (
                <div key={entry.id} className="flex items-center gap-3 py-3" data-google-app={entry.id}>
                  <button
                    type="button"
                    disabled={!server}
                    onClick={() => server && onOpen(server)}
                    className="flex min-w-0 flex-1 items-center gap-2.5 rounded-md text-left focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                  >
                    <ConnectorLogo connectorId={entry.id} name={entry.name} />
                    <div className="flex min-w-0 flex-col gap-0.5">
                      <span className="truncate text-sm font-medium">{entry.name}</span>
                      {status && !waiting ? (
                        <ConnectionStatusLine status={status} />
                      ) : (
                        <span className="truncate text-xs text-muted-foreground">{entry.description}</span>
                      )}
                    </div>
                  </button>
                  {waiting ? (
                    <div className="flex shrink-0 items-center gap-2">
                      <Spinner className="size-3.5 text-muted-foreground" />
                      <span className="text-xs text-muted-foreground max-sm:hidden">{t("settings.connectors.finish")}</span>
                      {pending.status === "waiting" ? (
                        <Button type="button" size="sm" variant="ghost" onClick={() => onReopen(key)}>
                          {t("shell.search.footer.open")}
                        </Button>
                      ) : null}
                      <Button type="button" size="sm" variant="outline" onClick={() => onCancel(key)}>
                        {t("common.cancel")}
                      </Button>
                    </div>
                  ) : server ? (
                    needsSignIn ? (
                      <Button type="button" size="sm" variant="outline" disabled={busy} onClick={() => onSignIn(server)}>
                        {t("settings.connectors.signIn")}
                      </Button>
                    ) : null
                  ) : (
                    <Button
                      type="button"
                      size="sm"
                      variant="primary"
                      disabled={busy || !ready || Boolean(saved && editing)}
                      title={ready ? undefined : t("settings.connectors.paste")}
                      onClick={() => onConnect(
                        entry,
                        !needsClient ? "" : editing ? clientId.trim() : saved.oauth_client_id ?? "",
                        needsClient && editing ? clientSecret : "",
                      )}
                      data-google-connect={entry.id}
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
