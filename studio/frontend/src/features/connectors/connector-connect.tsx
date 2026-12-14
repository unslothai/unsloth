// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import type { McpServerConfig } from "@/features/chat";
import { openExternalLink } from "@/lib/open-link";
import { ArrowUpRight01Icon, ViewIcon, ViewOffSlashIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { ChevronDownIcon, LockKeyholeIcon, PlugIcon } from "lucide-react";
import { useState } from "react";
import type { ConnectorEntry } from "./api";
import { ConnectorAddress, ConnectorError, CopyField, FieldRow, SubpageHeader } from "./connector-layout";
import { ConnectorLogo } from "./connector-logo";
import { canParseUrl } from "./connector-model";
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

export function SecretInput({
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
        className="h-10 pe-10 text-sm"
      />
      <button
        type="button"
        onClick={() => setShown((open) => !open)}
        className="absolute top-1/2 end-1.5 flex size-7 -translate-y-1/2 items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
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
          <Button type="button" size="sm" variant={state.popupBlocked ? "primary" : "ghost"} onClick={onReopen}>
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
    auth: editing ? (editing.use_oauth ? "oauth" : editingHeader ? "token" : "none") : (entry?.auth ?? "oauth"),
    tokenHeader: editingHeader?.[0] ?? entry?.token_header ?? "Authorization",
    token: "",
    clientId: editing?.oauth_client_id ?? "",
    clientSecret: "",
  }));
  const [urlTouched, setUrlTouched] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(Boolean(editing?.oauth_client_id));
  const set = (patch: Partial<ConnectValues>) => setValues((current) => ({ ...current, ...patch }));
  const custom = entry === null;
  const advancedHeaders = custom && Object.keys(editing?.headers ?? {}).length > 1;
  const name = custom ? values.name.trim() || "MCP" : entry.name;
  const waiting = signIn && signIn.status !== "failed";
  const needsClient = entry?.needs_client ?? false;
  const urlOk = /^https?:\/\//i.test(values.url.trim()) && canParseUrl(values.url.trim());
  const invalidUrl = urlTouched && Boolean(values.url.trim()) && !urlOk;
  const keepsSavedToken = Boolean(
    custom &&
      editing &&
      editingHeader &&
      values.auth === "token" &&
      values.tokenHeader === editingHeader[0] &&
      values.url.trim() === editing.url,
  );
  const canSubmit =
    !busy &&
    !waiting &&
    (custom ? values.name.trim().length > 0 && urlOk : true) &&
    (values.auth !== "token" || values.token.trim().length > 0 || keepsSavedToken) &&
    (values.auth !== "oauth" || !values.clientSecret || Boolean(values.clientId.trim())) &&
    (!needsClient ||
      Boolean(
        values.clientId.trim() &&
          (values.clientSecret ||
            (editing?.has_oauth_client_secret && values.clientId.trim() === editing.oauth_client_id)),
      ));
  const hasFields = custom || needsClient || values.auth === "token";
  const title = editing
    ? `${t("settings.apiKeys.audioApi.edit")} · ${editing.display_name}`
    : custom
      ? t("settings.connectors.custom")
      : entry.name;

  return (
    <div
      className="@container -mt-3 flex shrink-0 flex-col gap-5 pb-6"
      data-connector-connect={entry?.id ?? "custom"}
    >
      <SubpageHeader onBack={onBack} />
      <form
        className="flex w-full max-w-[calc(640px*var(--ui-space-scale,1))] flex-col gap-5"
        onSubmit={(event) => {
          event.preventDefault();
          if (canSubmit) onConnect(values);
        }}
      >
        <div className="flex items-start gap-3.5">
          <span className="flex size-12 shrink-0 items-center justify-center rounded-2xl border border-border/70 bg-muted/40">
            {entry ? (
              <ConnectorLogo connectorId={entry.id} name={entry.name} className="size-6" />
            ) : (
              <PlugIcon className="size-6 text-muted-foreground" />
            )}
          </span>
          <div className="flex min-w-0 flex-col gap-1">
            <h1 className="font-heading text-xl font-semibold [overflow-wrap:anywhere]">{title}</h1>
            <p className="text-sm leading-relaxed text-muted-foreground">
              {entry?.description ?? t("settings.connectors.customHint")}
            </p>
            {entry && <ConnectorAddress url={entry.url} docs={entry.docs_url} />}
          </div>
        </div>

        {hasFields && (
          <fieldset
            disabled={busy || Boolean(waiting)}
            className="flex min-w-0 flex-col gap-5 border-t border-border/70 pt-5"
          >
            {custom ? (
              <>
                <FieldRow stacked id="connector-name" label={t("settings.apiKeys.columnName")}>
                  <Input
                    id="connector-name"
                    value={values.name}
                    placeholder="MCP"
                    onChange={(event) => set({ name: event.target.value })}
                    className="h-10 text-sm"
                  />
                </FieldRow>
                <FieldRow stacked id="connector-url" label="MCP URL">
                  <Input
                    id="connector-url"
                    inputMode="url"
                    autoCapitalize="none"
                    autoCorrect="off"
                    aria-invalid={invalidUrl}
                    aria-describedby={invalidUrl ? "connector-url-error" : undefined}
                    onBlur={() => setUrlTouched(true)}
                    disabled={advancedHeaders}
                    value={values.url}
                    placeholder="https://example.com/mcp"
                    spellCheck={false}
                    onChange={(event) => set({ url: event.target.value })}
                    className="h-10 font-mono text-sm"
                  />
                  {invalidUrl ? (
                    <p id="connector-url-error" role="alert" className="mt-1.5 text-xs text-destructive">
                      {t("browser.capture.siteInvalid")}
                    </p>
                  ) : null}
                </FieldRow>
                <FieldRow
                  stacked
                  id="connector-auth"
                  label={t("settings.connectors.authentication")}
                  description={
                    advancedHeaders
                      ? t("shell.commandPalette.manageMcpServers")
                      : values.auth === "none" && editingHeader
                        ? `${t("common.delete")} ${t("settings.connectors.header")} · ${editingHeader[0]}`
                        : undefined
                  }
                >
                  <Select
                    disabled={advancedHeaders}
                    value={values.auth}
                    onValueChange={(value) => set({ auth: value as CustomAuth })}
                  >
                    <SelectTrigger id="connector-auth" className="h-10 w-full text-sm">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectItem value="oauth">OAuth 2.0</SelectItem>
                      <SelectItem value="token">{t("settings.connectors.token")}</SelectItem>
                      <SelectItem value="none">{t("settings.profile.noneLabel")}</SelectItem>
                    </SelectContent>
                  </Select>
                </FieldRow>
                {values.auth === "token" && !advancedHeaders ? (
                  <FieldRow stacked id="connector-header" label={t("settings.connectors.header")}>
                    <Input
                      id="connector-header"
                      value={values.tokenHeader}
                      spellCheck={false}
                      onChange={(event) => set({ tokenHeader: event.target.value })}
                      className="h-10 font-mono text-sm"
                    />
                  </FieldRow>
                ) : null}
              </>
            ) : null}

            {values.auth === "token" && !advancedHeaders ? (
              <FieldRow
                stacked
                id="connector-token"
                label={t("settings.connectors.token")}
                description={
                  <>
                    {custom ? "Bearer sk-…" : (entry?.token_hint ?? "")}
                    {entry?.token_url ? (
                      <>
                        {" "}
                        <button
                          type="button"
                          onClick={() => openExternalLink(entry.token_url ?? "")}
                          className="inline-flex items-center gap-0.5 rounded-sm font-medium text-foreground underline-offset-2 hover:underline"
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
                    className="flex w-full items-center gap-2 rounded-sm text-start text-sm font-medium text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring"
                  >
                    <ChevronDownIcon className={showAdvanced ? "size-4" : "size-4 -rotate-90 rtl:rotate-90"} />
                    {t("settings.chat.groups.advanced.title")}
                  </button>
                ) : null}
                {needsClient || showAdvanced ? (
                  <>
                    {entry?.client_hint ? (
                      <p className="py-2 text-xs leading-snug text-muted-foreground">{entry.client_hint}</p>
                    ) : null}
                    <FieldRow stacked id="connector-redirect" label={t("settings.connectors.redirect")}>
                      <CopyField id="connector-redirect" value={callbackUrl} />
                    </FieldRow>
                    <FieldRow stacked id="connector-client-id" label="Client ID">
                      <Input
                        id="connector-client-id"
                        value={values.clientId}
                        spellCheck={false}
                        onChange={(event) => set({ clientId: event.target.value })}
                        className="h-10 font-mono text-sm"
                      />
                    </FieldRow>
                    <FieldRow
                      stacked
                      id="connector-client-secret"
                      label={t("settings.connectors.secret")}
                      description={editing?.has_oauth_client_secret ? t("settings.connectors.saved") : undefined}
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
          </fieldset>
        )}

        {error && <ConnectorError>{error}</ConnectorError>}

        {waiting && signIn ? (
          <SignInWaiting name={name} state={signIn} onReopen={onReopen} onCancel={onCancelSignIn} />
        ) : (
          <div className="flex flex-wrap items-center justify-end gap-3 border-t border-border/70 pt-4">
            {!editing && (
              <p className="me-auto flex items-center gap-2 text-xs leading-relaxed text-muted-foreground">
                <LockKeyholeIcon className="size-3.5 shrink-0" />
                {t("settings.connectors.off")}
              </p>
            )}
            <div className="flex gap-2">
              <Button type="button" variant="outline" size="sm" onClick={onBack} disabled={busy}>
                {t("common.cancel")}
              </Button>
              <Button type="submit" variant="primary" size="sm" disabled={!canSubmit} data-connector-submit="">
                {busy ? <Spinner className="size-3.5" data-icon="inline-start" /> : null}
                {editing
                  ? t("common.save")
                  : values.auth === "oauth"
                    ? t("settings.connectors.signIn")
                    : t("settings.connectors.connect")}
              </Button>
            </div>
          </div>
        )}
      </form>
    </div>
  );
}
