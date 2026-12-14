// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import type { McpServerConfig } from "@/features/chat";
import { openExternalLink } from "@/lib/open-link";
import { ArrowUpRight01Icon, ViewIcon, ViewOffSlashIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useState } from "react";
import type { ConnectorEntry } from "./api";
import { CopyField, FieldRow, SubpageHeader } from "./connector-layout";
import { ConnectorLogo } from "./connector-logo";
import { canParseUrl, serverHost } from "./connector-model";
import type { SignInState } from "./use-connector-sign-in";

export type CustomAuth = "oauth" | "token" | "none";

export interface ConnectValues {
  name: string;
  url: string;
  auth: CustomAuth;
  tokenHeader: string;
  token: string;
  clientId: string;
  clientSecret: string;
}

function SecretInput({
  id,
  value,
  placeholder,
  showLabel,
  hideLabel,
  onChange,
}: {
  id: string;
  value: string;
  placeholder?: string;
  showLabel: string;
  hideLabel: string;
  onChange: (value: string) => void;
}) {
  const [shown, setShown] = useState(false);
  return (
    <div className="relative">
      <Input
        id={id}
        type={shown ? "text" : "password"}
        autoComplete="off"
        spellCheck={false}
        value={value}
        placeholder={placeholder}
        onChange={(event) => onChange(event.target.value)}
        className="h-9 pr-9 text-sm"
      />
      <button
        type="button"
        onClick={() => setShown((open) => !open)}
        className="absolute top-1/2 right-1.5 flex size-5 -translate-y-1/2 items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
        aria-label={shown ? hideLabel : showLabel}
      >
        <HugeiconsIcon icon={shown ? ViewOffSlashIcon : ViewIcon} className="size-3.5" />
      </button>
    </div>
  );
}

export function SignInWaiting({
  name,
  state,
  onReopen,
  onCancel,
}: {
  name: string;
  state: SignInState;
  onReopen: () => void;
  onCancel: () => void;
}) {
  const t = useT();
  const finishing = state.status === "finishing";
  return (
    <div
      role="status"
      data-connector-sign-in={state.status}
      className="flex flex-col gap-3 rounded-2xl border border-border/60 bg-muted/30 p-4"
    >
      <div className="flex items-start gap-3">
        <Spinner className="mt-0.5 size-4 shrink-0 text-muted-foreground" />
        <div className="flex min-w-0 flex-col gap-0.5">
          <span className="text-sm font-medium">
            {name} · {state.popupBlocked ? t("settings.connectors.blocked") : t("settings.connectors.signingIn")}
          </span>
          {state.status === "waiting" ? (
            <span className="text-xs leading-snug text-muted-foreground">{t("settings.connectors.finish")}</span>
          ) : null}
        </div>
      </div>
      <div className="flex flex-wrap justify-end gap-2">
        {state.status === "waiting" ? (
          <Button
            type="button"
            size="sm"
            variant={state.popupBlocked ? "primary" : "ghost"}
            onClick={onReopen}
          >
            <HugeiconsIcon icon={ArrowUpRight01Icon} data-icon="inline-start" />
            {t("shell.search.footer.open")} · {t("settings.connectors.signIn")}
          </Button>
        ) : null}
        <Button type="button" size="sm" variant="outline" onClick={onCancel} disabled={finishing}>
          {t("common.cancel")}
        </Button>
      </div>
    </div>
  );
}

export function ConnectorConnect({
  entry,
  editing,
  callbackUrl,
  signIn,
  busy,
  error,
  onBack,
  onConnect,
  onReopen,
  onCancelSignIn,
}: {
  entry: ConnectorEntry | null;
  editing: McpServerConfig | null;
  callbackUrl: string;
  signIn: SignInState | undefined;
  busy: boolean;
  error: string | null;
  onBack: () => void;
  onConnect: (values: ConnectValues) => void;
  onReopen: () => void;
  onCancelSignIn: () => void;
}) {
  const t = useT();
  const editingHeader = Object.entries(editing?.headers ?? {}).find(
    ([key]) => !entry || key.toLowerCase() === entry.token_header?.toLowerCase(),
  );
  const [values, setValues] = useState<ConnectValues>(() => ({
    name: editing?.display_name ?? entry?.name ?? "",
    url: editing?.url ?? entry?.url ?? "",
    auth: editing
      ? editing.use_oauth
        ? "oauth"
        : editingHeader
          ? "token"
          : "none"
      : entry?.auth ?? "oauth",
    tokenHeader: editingHeader?.[0] ?? entry?.token_header ?? "Authorization",
    token: "",
    clientId: editing?.oauth_client_id ?? "",
    clientSecret: "",
  }));
  const [showAdvanced, setShowAdvanced] = useState(Boolean(editing?.oauth_client_id));
  const set = (patch: Partial<ConnectValues>) => setValues((current) => ({ ...current, ...patch }));
  const custom = entry === null;
  const advancedHeaders = custom && Object.keys(editing?.headers ?? {}).length > 1;
  const name = custom ? values.name.trim() || "MCP" : entry.name;
  const waiting = signIn && signIn.status !== "failed";
  const needsClient = entry?.needs_client ?? false;
  const urlOk = /^https?:\/\//i.test(values.url.trim()) && canParseUrl(values.url.trim());
  const urlInvalid = Boolean(values.url.trim()) && !urlOk;
  const keepsSavedToken = Boolean(custom && editing && editingHeader && values.auth === "token"
    && values.tokenHeader === editingHeader[0] && values.url.trim() === editing.url);
  const canSubmit =
    !busy &&
    !waiting &&
    (custom ? values.name.trim().length > 0 && urlOk : true) &&
    (values.auth !== "token" || values.token.trim().length > 0 || keepsSavedToken) &&
    (!needsClient || (values.clientId.trim().length > 0 && values.clientSecret.length > 0));
  const title = editing ? `${t("settings.apiKeys.audioApi.edit")} · ${editing.display_name}` : custom ? t("settings.connectors.custom") : entry.name;

  return (
    <div className="@container -mt-3 flex shrink-0 flex-col gap-2" data-connector-connect={entry?.id ?? "custom"}>
      <SubpageHeader title={title} onBack={onBack} />
      <div className="flex max-w-[calc(760px*var(--ui-space-scale,1))] flex-col gap-3">
        {entry ? (
          <div className="flex items-start gap-4 pt-2 pb-1">
            <span className="flex size-11 shrink-0 items-center justify-center rounded-2xl border border-border/60 bg-background">
              <ConnectorLogo connectorId={entry.id} name={entry.name} className="size-6" />
            </span>
            <div className="flex min-w-0 flex-col gap-1">
              <h1 className="text-xl font-semibold font-heading">{entry.name}</h1>
              <p className="text-sm text-muted-foreground">{entry.description}</p>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
                <span className="font-mono">{serverHost(entry.url)}</span>
                {entry.docs_url ? (
                  <button
                    type="button"
                    onClick={() => openExternalLink(entry.docs_url ?? "")}
                    className="inline-flex items-center gap-0.5 rounded-sm text-control-accent underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                  >
                    {t("settings.agents.docs")}
                    <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
                  </button>
                ) : null}
              </div>
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-1 pt-2 pb-1">
            <h1 className="text-xl font-semibold font-heading">
              {title}
            </h1>
            <p className="text-sm text-muted-foreground">
              MCP · HTTP(S) · {t("shell.commandPalette.manageMcpServers")}
            </p>
          </div>
        )}

        {!editing ? (
          <p className="text-sm text-muted-foreground">{t("settings.connectors.off")}</p>
        ) : null}

        <section className="flex flex-col">
          {custom ? (
            <>
              <FieldRow id="connector-name" label={t("settings.apiKeys.columnName")}>
                <Input
                  id="connector-name"
                  value={values.name}
                  placeholder="MCP"
                  onChange={(event) => set({ name: event.target.value })}
                  className="h-9 text-sm"
                />
              </FieldRow>
              <FieldRow id="connector-url" label="MCP URL">
                <Input
                  id="connector-url"
                  disabled={advancedHeaders}
                  value={values.url}
                  placeholder="https://example.com/mcp"
                  spellCheck={false}
                  aria-invalid={urlInvalid || undefined}
                  aria-describedby={urlInvalid ? "connector-url-error" : undefined}
                  onChange={(event) => set({ url: event.target.value })}
                  className="h-9 font-mono text-sm"
                />
                {urlInvalid ? (
                  <p id="connector-url-error" className="mt-1 text-xs text-destructive">http://… · https://…</p>
                ) : null}
              </FieldRow>
              <FieldRow id="connector-auth" label={t("settings.connectors.signIn")} description={advancedHeaders ? t("shell.commandPalette.manageMcpServers") : undefined}>
                <Select disabled={advancedHeaders} value={values.auth} onValueChange={(value) => set({ auth: value as CustomAuth })}>
                  <SelectTrigger id="connector-auth" className="h-9 w-full text-sm">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="oauth">OAuth 2.0</SelectItem>
                    <SelectItem value="token">API · {t("settings.connectors.token")}</SelectItem>
                    <SelectItem value="none">{t("settings.profile.noneLabel")}</SelectItem>
                  </SelectContent>
                </Select>
              </FieldRow>
              {values.auth === "token" && !advancedHeaders ? (
                <FieldRow
                  id="connector-header"
                  label={t("settings.connectors.header")}
                  description={t("settings.connectors.headerHint", { header: "Authorization" })}
                >
                  <Input
                    id="connector-header"
                    value={values.tokenHeader}
                    spellCheck={false}
                    onChange={(event) => set({ tokenHeader: event.target.value })}
                    className="h-9 font-mono text-sm"
                  />
                </FieldRow>
              ) : null}
            </>
          ) : null}

          {values.auth === "token" && !advancedHeaders ? (
            <FieldRow
              id="connector-token"
              label={t("settings.connectors.token")}
              description={
                <>
                  {custom
                    ? "Bearer sk-…"
                    : (entry?.token_hint ?? "")}
                  {entry?.token_url ? (
                    <>
                      {" "}
                      <button
                        type="button"
                        onClick={() => openExternalLink(entry.token_url ?? "")}
                        className="inline-flex items-center gap-0.5 rounded-sm text-control-accent underline-offset-2 hover:underline"
                      >
                        {t("settings.connectors.create")}
                        <HugeiconsIcon icon={ArrowUpRight01Icon} className="size-3" />
                      </button>
                    </>
                  ) : null}
                </>
              }
            >
              <SecretInput
                id="connector-token"
                value={values.token}
                placeholder={keepsSavedToken ? t("settings.connectors.saved") : t("settings.connectors.token")}
                showLabel={t("settings.general.showToken")}
                hideLabel={t("settings.general.hideToken")}
                onChange={(token) => set({ token })}
              />
            </FieldRow>
          ) : null}

          {values.auth === "oauth" && (needsClient || custom) ? (
            <>
              {custom && !needsClient ? (
                <button
                  type="button"
                  aria-expanded={showAdvanced}
                  onClick={() => setShowAdvanced((open) => !open)}
                  className="self-start rounded-md py-2 text-xs font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                >
                  OAuth 2.0 · Client ID {showAdvanced ? "−" : "+"}
                </button>
              ) : null}
              {needsClient || showAdvanced ? (
                <>
                  {entry?.client_hint ? (
                    <p className="py-2 text-xs leading-snug text-muted-foreground">{entry.client_hint}</p>
                  ) : null}
                  <FieldRow
                    id="connector-redirect"
                    label={t("settings.connectors.redirect")}
                  >
                    <CopyField id="connector-redirect" value={callbackUrl} />
                  </FieldRow>
                  <FieldRow id="connector-client-id" label="Client ID">
                    <Input
                      id="connector-client-id"
                      value={values.clientId}
                      spellCheck={false}
                      onChange={(event) => set({ clientId: event.target.value })}
                      className="h-9 font-mono text-sm"
                    />
                  </FieldRow>
                  <FieldRow
                    id="connector-client-secret"
                    label={t("settings.connectors.secret")}
                    description={
                      editing?.has_oauth_client_secret ? t("settings.connectors.saved") : undefined
                    }
                  >
                    <SecretInput
                      id="connector-client-secret"
                      value={values.clientSecret}
                      showLabel={t("settings.connectors.showSecret")}
                      hideLabel={t("settings.connectors.hideSecret")}
                      onChange={(clientSecret) => set({ clientSecret })}
                    />
                  </FieldRow>
                </>
              ) : null}
            </>
          ) : null}
        </section>

        {error ? (
          <p role="alert" className="text-xs leading-snug text-destructive" data-connector-error="">
            {error}
          </p>
        ) : null}

        {waiting && signIn ? (
          <SignInWaiting name={name} state={signIn} onReopen={onReopen} onCancel={onCancelSignIn} />
        ) : (
          <div className="-mb-3 flex flex-wrap items-center justify-end gap-2">
            <Button type="button" variant="outline" size="sm" onClick={onBack} disabled={busy}>
              {t("common.cancel")}
            </Button>
            <Button
              type="button"
              variant="primary"
              size="sm"
              disabled={!canSubmit}
              onClick={() => onConnect(values)}
              data-connector-submit=""
            >
              {busy ? <Spinner className="size-3.5" data-icon="inline-start" /> : null}
              {editing
                ? t("common.save")
                : values.auth === "oauth"
                  ? t("settings.connectors.signIn")
                  : t("settings.connectors.connect")}
            </Button>
          </div>
        )}
      </div>
    </div>
  );
}
