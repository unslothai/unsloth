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
import { CheckIcon, ChevronDownIcon, ChevronRightIcon, FileUpIcon } from "lucide-react";
import { SecretInput, SignInWaiting } from "./connector-connect";
import { ConnectorError, CopyField, FieldRow, SubpageHeader } from "./connector-layout";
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
    <li className="flex gap-3 py-4">
      <span className="flex size-6 shrink-0 items-center justify-center rounded-full bg-muted text-xs font-medium text-foreground">
        {n}
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-2">
        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <span className="text-sm font-medium">{title}</span>
          {link ? (
            <button
              type="button"
              onClick={() => openExternalLink(link.url)}
              className="inline-flex items-center gap-0.5 rounded-sm text-xs font-medium text-foreground underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
            >
              {link.label}
              <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
            </button>
          ) : null}
        </div>
        {children ? (
          <div className="flex min-w-0 flex-col items-stretch gap-2 text-xs leading-relaxed text-muted-foreground">
            {children}
          </div>
        ) : null}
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
  const [imported, setImported] = useState(false);
  const [reading, setReading] = useState(false);
  const ready =
    !needsClient ||
    (!reading &&
      !importError &&
      (editing ? Boolean(clientId.trim() && clientSecret.trim()) : Boolean(saved.has_oauth_client_secret)));
  const connected = [...servers.values()].filter((row) => authState[row.id] === "signed_in").length;

  return (
    <div className="@container -mt-3 flex shrink-0 flex-col gap-5" data-google-workspace="">
      <SubpageHeader onBack={onBack} />
      <div className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-col gap-5 pb-6">
        <div className="flex items-center gap-3.5">
          <span className="flex size-12 shrink-0 items-center justify-center rounded-2xl border border-border/70 bg-muted/40">
            <ConnectorLogo connectorId={GOOGLE_WORKSPACE_ID} name="Google Workspace" className="size-6" />
          </span>
          <div className="flex min-w-0 flex-col gap-1">
            <h1 className="text-xl font-semibold font-heading">Google Workspace</h1>
            {connected > 0 && (
              <p className="text-sm text-muted-foreground">
                {t("settings.connectors.connected")} · {connected}/{entries.length}
              </p>
            )}
          </div>
        </div>

        {needsClient ? (
          editing ? (
            <section className="rounded-2xl border border-border/80 px-5 @max-[420px]:px-3.5">
              <ol className="flex flex-col divide-y divide-border/60">
                <Step
                  n={1}
                  title={t("settings.connectors.personal")}
                  link={{ label: "Google Cloud", url: googlePersonalSetup(isTauri) }}
                >
                  {isTauri ? t("settings.connectors.desktopClient") : t("settings.connectors.client")}
                  {!isTauri && <CopyField id="google-redirect" value={callbackUrl} />}
                  <p>{t("settings.connectors.personalAccount")}</p>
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
                      setImported(false);
                      setImportError(false);
                      try {
                        const text = file.size <= 64 * 1024 ? await file.text() : "";
                        const client = parseGoogleClient(text, isTauri, callbackUrl);
                        setImportError(!client);
                        if (client) {
                          setImported(true);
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
                  <Button
                    type="button"
                    className="self-start"
                    size="sm"
                    variant="outline"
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
                  {importError && <ConnectorError>{t("settings.connectors.invalidClient")}</ConnectorError>}
                  <fieldset
                    disabled={busy || reading}
                    className="mt-1 grid min-w-0 grid-cols-1 gap-3 text-foreground @min-[570px]:grid-cols-2"
                  >
                    <FieldRow stacked id="google-client-id" label="Client ID">
                      <Input
                        id="google-client-id"
                        value={clientId}
                        spellCheck={false}
                        placeholder="1234-abc.apps.googleusercontent.com"
                        autoComplete="off"
                        onChange={(event) => {
                          setImported(false);
                          setImportError(false);
                          setClientId(event.target.value);
                        }}
                        className="h-10 font-mono text-xs md:text-xs"
                      />
                    </FieldRow>
                    <FieldRow stacked id="google-client-secret" label={t("settings.connectors.secret")}>
                      <SecretInput
                        id="google-client-secret"
                        value={clientSecret}
                        showLabel={t("settings.connectors.showSecret")}
                        hideLabel={t("settings.connectors.hideSecret")}
                        onChange={(value) => {
                          setImported(false);
                          setImportError(false);
                          setClientSecret(value);
                        }}
                      />
                    </FieldRow>
                  </fieldset>
                  {saved && (
                    <p className="text-amber-700 dark:text-amber-400">{t("settings.connectors.googleChange")}</p>
                  )}
                </Step>
              </ol>
              <details className="group/help border-t border-border/60 py-3 text-sm">
                <summary className="flex cursor-pointer items-center gap-2 rounded-sm text-xs font-medium text-muted-foreground hover:text-foreground">
                  <ChevronDownIcon className="size-4 -rotate-90 group-open/help:rotate-0 rtl:rotate-90" />
                  {t("settings.chat.groups.advanced.title")}
                </summary>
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
                    link={{
                      label: t("shell.search.footer.open"),
                      url: "https://console.cloud.google.com/auth/branding",
                    }}
                  >
                    {t("settings.connectors.testUser")}
                  </Step>
                  <Step
                    n={4}
                    title={t("settings.connectors.client")}
                    link={{
                      label: t("shell.search.footer.open"),
                      url: "https://console.cloud.google.com/auth/clients",
                    }}
                  >
                    <CopyField id="google-web-redirect" value={callbackUrl} />
                  </Step>
                </ol>
              </details>
              {saved ? (
                <div className="flex justify-end gap-2 pb-4">
                  <Button
                    type="button"
                    size="sm"
                    variant="ghost"
                    disabled={busy || reading}
                    onClick={() => {
                      setClientId(saved.oauth_client_id ?? "");
                      setClientSecret("");
                      setImportError(false);
                      setImported(false);
                      setEditing(false);
                    }}
                  >
                    {t("common.cancel")}
                  </Button>
                  <Button
                    type="button"
                    size="sm"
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
              ) : null}
            </section>
          ) : (
            <FieldRow label="Google OAuth" description={saved?.oauth_client_id ?? ""}>
              <div className="flex justify-end">
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={busy}
                  onClick={() => {
                    setClientId(saved.oauth_client_id ?? "");
                    setClientSecret("");
                    setEditing(true);
                  }}
                >
                  {t("settings.resources.storage.changeAction")}
                </Button>
              </div>
            </FieldRow>
          )
        ) : null}

        {needsClient && !editing && connected < entries.length ? (
          <p className="text-sm text-muted-foreground">{t("settings.connectors.personalAccount")}</p>
        ) : null}

        {error ? <ConnectorError>{error}</ConnectorError> : null}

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
                <div key={entry.id} className="flex flex-wrap items-center gap-3 py-3" data-google-app={entry.id}>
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
                        name={entry.name}
                        state={pending}
                        onReopen={() => onReopen(key)}
                        onCancel={() => onCancel(key)}
                      />
                    </div>
                  ) : server ? (
                    needsSignIn ? (
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        disabled={busy}
                        onClick={() => onSignIn(server)}
                      >
                        {t("settings.connectors.signIn")}
                      </Button>
                    ) : (
                      <Button
                        type="button"
                        variant="ghost"
                        size="icon-sm"
                        aria-label={entry.name}
                        onClick={() => onOpen(server)}
                      >
                        <ChevronRightIcon className="size-4 rtl:rotate-180" />
                      </Button>
                    )
                  ) : (
                    <Button
                      type="button"
                      size="sm"
                      variant="outline"
                      disabled={busy || !ready || Boolean(saved && editing)}
                      title={ready ? undefined : t("settings.connectors.paste")}
                      onClick={() =>
                        onConnect(
                          entry,
                          !needsClient ? "" : editing ? clientId.trim() : (saved.oauth_client_id ?? ""),
                          needsClient && editing ? clientSecret : "",
                        )
                      }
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
