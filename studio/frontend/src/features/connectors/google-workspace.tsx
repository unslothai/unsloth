// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { ConnectionStatusLine } from "@/features/chat/connection-row";
import type { McpServerConfig } from "@/features/chat/api/mcp-servers-api";
import { SettingsSection } from "@/features/settings/components/settings-section";
import { openExternalLink } from "@/lib/open-link";
import { ArrowUpRight01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useState } from "react";
import type { ConnectorEntry } from "./api";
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
  statusFor,
  signIn,
  busy,
  error,
  onBack,
  onOpen,
  onConnect,
  onSignIn,
  onReopen,
  onCancel,
}: {
  entries: ConnectorEntry[];
  servers: Map<string, McpServerConfig>;
  callbackUrl: string;
  statusFor: (server: McpServerConfig) => ConnectorStatus;
  signIn: (key: string) => SignInState | undefined;
  busy: boolean;
  error: string | null;
  onBack: () => void;
  onOpen: (server: McpServerConfig) => void;
  onConnect: (entry: ConnectorEntry, clientId: string, clientSecret: string) => void;
  onSignIn: (server: McpServerConfig) => void;
  onReopen: (key: string) => void;
  onCancel: (key: string) => void;
}) {
  const saved = [...servers.values()].find((server) => server.oauth_client_id);
  const needsClient = entries.some((entry) => entry.needs_client);
  const [editing, setEditing] = useState(needsClient && !saved);
  const [clientId, setClientId] = useState(saved?.oauth_client_id ?? "");
  const [clientSecret, setClientSecret] = useState("");
  const savedSecret = Boolean(saved?.has_oauth_client_secret) && clientId.trim() === saved?.oauth_client_id;
  const ready = !needsClient || (clientId.trim().length > 0 && (clientSecret.length > 0 || savedSecret));
  const connected = entries.filter((entry) => servers.has(entry.id)).length;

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
              Gmail, Drive, Calendar, Sheets, Docs and Slides. {connected} of {entries.length} connected.
            </p>
          </div>
        </div>

        {needsClient ? (
          editing ? (
            <SettingsSection
              title="Set up your Google app"
              description="Google needs a free sign-in key from your own Google account. It takes about 5 minutes, once for all six apps. No coding needed."
            >
              <ol className="flex flex-col">
                <Step
                  n={1}
                  title="Create a project in Google Cloud"
                  link={{ label: "Open Google Cloud", url: "https://console.cloud.google.com/projectcreate" }}
                >
                  Sign in with your Google account, name it anything (for example Unsloth) and click Create.
                </Step>
                <Step n={2} title="Turn on Gmail, Drive and the others" link={{ label: "Turn on", url: ENABLE_APIS_URL }}>
                  Pick your new project, then click Next and Enable.
                </Step>
                <Step
                  n={3}
                  title="Set up the sign-in screen"
                  link={{ label: "Open", url: "https://console.cloud.google.com/auth/branding" }}
                >
                  Click Get started. App name: Unsloth Studio. Choose your email, pick External (or Internal for
                  a work account) and click Create. Then open Audience and click Publish app, so you stay signed
                  in.
                </Step>
                <Step
                  n={4}
                  title="Create your sign-in key"
                  link={{ label: "Open", url: "https://console.cloud.google.com/auth/clients" }}
                >
                  <span>
                    Click Create client. Application type: Web application. Under Authorized redirect URIs click Add URI and paste
                    this. Tick "Use this client for an AI-powered agent", then click Create.
                  </span>
                  <div className="mt-1.5">
                    <CopyField id="google-redirect" value={callbackUrl} />
                  </div>
                </Step>
                <Step n={5} title="Paste the Client ID and Client secret Google shows you">
                  When you connect, Google may say the app isn't verified. That's expected for your own app: click
                  Advanced, then Go to Unsloth Studio.
                </Step>
              </ol>
              <FieldRow id="google-client-id" label="Client ID">
                <Input
                  id="google-client-id"
                  value={clientId}
                  spellCheck={false}
                  placeholder="1234-abc.apps.googleusercontent.com"
                  onChange={(event) => setClientId(event.target.value)}
                  className="h-9 font-mono text-sm"
                />
              </FieldRow>
              <FieldRow
                id="google-client-secret"
                label="Client secret"
                description={savedSecret ? "Saved. Leave empty to keep it." : undefined}
              >
                <Input
                  id="google-client-secret"
                  type="password"
                  autoComplete="off"
                  value={clientSecret}
                  onChange={(event) => setClientSecret(event.target.value)}
                  className="h-9 text-sm"
                />
              </FieldRow>
              {saved ? (
                <div className="flex justify-end">
                  <Button type="button" size="sm" variant="ghost" onClick={() => setEditing(false)}>
                    Done
                  </Button>
                </div>
              ) : null}
            </SettingsSection>
          ) : (
            <FieldRow label="Google app" description={saved?.oauth_client_id ?? ""}>
              <div className="flex justify-end">
                <Button type="button" size="sm" variant="outline" onClick={() => setEditing(true)}>
                  Change
                </Button>
              </div>
            </FieldRow>
          )
        ) : null}

        {error ? (
          <p role="alert" className="text-xs leading-snug text-destructive" data-connector-error="">
            {error}
          </p>
        ) : null}

        <SettingsSection title="Apps">
          <div className="flex flex-col divide-y divide-border/50">
            {entries.map((entry) => {
              const server = servers.get(entry.id);
              const newKey = `new:${entry.id}`;
              const key = signIn(newKey) || !server ? newKey : server.id;
              const pending = signIn(key);
              const waiting = pending && pending.status !== "failed";
              const status = server ? statusFor(server) : null;
              const needsSignIn = status?.action === "sign-in" || status?.action === "reconnect";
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
                      <span className="text-xs text-muted-foreground max-sm:hidden">Finish in the sign-in window</span>
                      {pending.status === "waiting" ? (
                        <Button type="button" size="sm" variant="ghost" onClick={() => onReopen(key)}>
                          Open
                        </Button>
                      ) : null}
                      <Button type="button" size="sm" variant="outline" onClick={() => onCancel(key)}>
                        Cancel
                      </Button>
                    </div>
                  ) : server ? (
                    needsSignIn ? (
                      <Button type="button" size="sm" variant="outline" disabled={busy} onClick={() => onSignIn(server)}>
                        Sign in
                      </Button>
                    ) : null
                  ) : (
                    <Button
                      type="button"
                      size="sm"
                      variant="primary"
                      disabled={busy || !ready}
                      title={ready ? undefined : "Add your Google app above first"}
                      onClick={() => onConnect(entry, clientId.trim(), clientSecret)}
                      data-google-connect={entry.id}
                    >
                      Connect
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
