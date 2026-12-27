// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useT } from "@/i18n";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { SegmentedControl } from "@/components/segmented-control";
import { createMcpServer, decodeMcpStdioCommand, testMcpServer, updateMcpServer, type McpServerConfig } from "@/features/chat";
import { changedImageMappings } from "@/features/chat/api/mcp-image";
import {
  DEFAULT_MCP_OAUTH_CALLBACK_HOST,
  encodeMcpStdioCommand,
  type McpImageInputMapping,
  type McpOauthCallbackHost,
} from "@/features/chat/api/mcp-servers-api";
import { McpImageMappings } from "@/features/chat/mcp-image-mappings";
import { createMcpStdioSnapshot, resolveMcpStdioUrl, type McpStdioSnapshot } from "@/features/chat/mcp-server-form";
import { TrashIcon } from "@/lib/hugeicons-derived";
import { PlusSignIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useState } from "react";
import { SecretInput } from "./connector-connect";
import { ConnectorError, FieldRow, SubpageHeader } from "./connector-layout";
import { isLocalServer } from "./connector-model";

const FOLDER_VARIABLE = "UNSLOTH_MCP_FOLDER";

type Row = { id: string; key: string; value: string };

let rowIds = 0;
const newRow = (key = "", value = ""): Row => ({ id: `row-${++rowIds}`, key, value });

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function ListHeading({ label, add, disabled, onAdd }: {
  label: string;
  add: string;
  disabled: boolean;
  onAdd: () => void;
}) {
  return (
    <div className="flex items-center justify-between">
      <Label className="text-sm">{label}</Label>
      <Button type="button" variant="ghost" size="sm" onClick={onAdd} disabled={disabled}>
        <HugeiconsIcon icon={PlusSignIcon} className="size-3.5" />
        {add}
      </Button>
    </div>
  );
}

function RemoveRow({ label, disabled, onRemove }: { label: string; disabled: boolean; onRemove: () => void }) {
  return (
    <Button type="button" variant="ghost" size="icon" onClick={onRemove} disabled={disabled} aria-label={label}>
      <HugeiconsIcon icon={TrashIcon} className="size-3.5" />
    </Button>
  );
}

export type ServerKind = "local" | "remote";

export function ServerKindSwitch({ value, onChange }: { value: ServerKind; onChange: (value: ServerKind) => void }) {
  const t = useT();
  return (
    <FieldRow label={t("settings.connectors.serverKind")}>
      <SegmentedControl
        value={value}
        onValueChange={onChange}
        ariaLabel={t("settings.connectors.serverKind")}
        className="w-auto"
        options={[
          { value: "local", label: t("settings.connectors.kindLocal") },
          { value: "remote", label: t("settings.connectors.kindRemote") },
        ]}
      />
    </FieldRow>
  );
}

export function ServerForm({ server, kindSwitch, onBack, onSaved }: {
  server: McpServerConfig | null;
  kindSwitch?: ReactNode;
  onBack: () => void;
  onSaved: (server: McpServerConfig) => void;
}) {
  const t = useT();
  const local = !server || isLocalServer(server);
  const saved = server?.headers ?? {};
  const [name, setName] = useState(server?.display_name ?? "");
  const [address, setAddress] = useState(local ? "" : (server?.url ?? ""));
  const [args, setArgs] = useState<Row[]>([]);
  const [snapshot, setSnapshot] = useState<McpStdioSnapshot | null>(null);
  const [folder, setFolder] = useState(saved[FOLDER_VARIABLE] ?? "");
  const [pairs, setPairs] = useState<Row[]>(() =>
    Object.entries(saved).filter(([key]) => key !== FOLDER_VARIABLE).map(([key, value]) => newRow(key, value)),
  );
  const [useOauth, setUseOauth] = useState(server?.use_oauth ?? false);
  const [clientId, setClientId] = useState(server?.oauth_client_id ?? "");
  const [clientSecret, setClientSecret] = useState("");
  const [callbackHost, setCallbackHost] = useState<McpOauthCallbackHost>(
    server?.oauth_callback_host ?? DEFAULT_MCP_OAUTH_CALLBACK_HOST,
  );
  const [images, setImages] = useState<McpImageInputMapping[]>(server?.image_input_mappings ?? []);
  const [reading, setReading] = useState(Boolean(server) && local);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [failedTest, setFailedTest] = useState(false);
  const [edited, setEdited] = useState(false);

  const savedUrl = server?.url;
  useEffect(() => {
    if (!local || !savedUrl) return;
    let stopped = false;
    decodeMcpStdioCommand(savedUrl)
      .then((decoded) => {
        if (stopped) return;
        setAddress(decoded.command);
        setArgs((decoded.arguments ?? []).map((value) => newRow("", value)));
        setSnapshot(createMcpStdioSnapshot(savedUrl, decoded.command, decoded.arguments ?? []));
      })
      .catch((cause) => !stopped && setError(errorText(cause)))
      .finally(() => !stopped && setReading(false));
    return () => {
      stopped = true;
    };
  }, [local, savedUrl]);

  const busy = reading || saving;
  const change = <T,>(set: (value: T) => void) => (value: T) => {
    set(value);
    setEdited(true);
    setFailedTest(false);
  };
  const changePairs = change(setPairs);
  const changeArgs = change(setArgs);
  const words = local
    ? { label: "Environment variables", add: "Add variable", key: "Variable name", value: "Variable value", remove: "Remove variable" }
    : { label: "Headers", add: "Add header", key: "Header name", value: "Header value", remove: "Remove header" };

  // Guides print one line: "npx -y some-server". A path may hold spaces of its own, so only a bare name counts.
  async function splitCommand() {
    if (server || args.length > 0 || !/^[\w.-]+\s+\S/.test(address.trim())) return;
    try {
      const { command, arguments: rest } = await decodeMcpStdioCommand(address.trim());
      setAddress(command);
      setArgs((rest ?? []).map((value) => newRow("", value)));
    } catch {
    }
  }

  async function save(untested: boolean) {
    setSaving(true);
    setError(null);
    try {
      const entries = pairs.filter((row) => row.key.trim()).map((row) => [row.key.trim(), row.value]);
      if (local && folder.trim()) entries.push([FOLDER_VARIABLE, folder.trim()]);
      const headers = entries.length ? (Object.fromEntries(entries) as Record<string, string>) : null;
      let url = address.trim();
      if (local) {
        const next = resolveMcpStdioUrl(address, args.map((row) => row.value), snapshot);
        url = next.kind === "reuse"
          ? next.url
          : (await encodeMcpStdioCommand({ command: next.command, arguments: next.arguments })).url;
      }
      const oauth = local ? false : useOauth;
      if ((edited || !server) && !oauth && !untested) {
        const probe = await testMcpServer({ url, headers: headers ?? undefined, serverId: server?.id });
        if (!probe.ok) {
          setFailedTest(true);
          setError(probe.error ?? t("settings.connectors.failed"));
          return;
        }
      }
      if (!server) {
        onSaved(await createMcpServer({ displayName: name.trim(), url, headers: headers ?? undefined }));
        return;
      }
      onSaved(await updateMcpServer(server.id, {
        displayName: name.trim(),
        url: url === server.url ? undefined : url,
        headers,
        ...(oauth
          ? {
              useOauth: true,
              oauthClientId: clientId.trim() || null,
              oauthCallbackHost: callbackHost,
              ...(clientSecret ? { oauthClientSecret: clientSecret } : {}),
            }
          : server.use_oauth ? { useOauth: false } : {}),
        imageInputMappings: changedImageMappings(server.image_input_mappings ?? [], images),
      }));
    } catch (cause) {
      setError(errorText(cause));
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="@container -mt-3 flex shrink-0 flex-col gap-5 pb-6" data-server-form={server?.id ?? "new"}>
      <SubpageHeader onBack={onBack} parent={server?.display_name} />
      <form
        className="flex w-full max-w-[calc(640px*var(--ui-space-scale,1))] flex-col gap-5"
        aria-busy={busy}
        onSubmit={(event) => {
          event.preventDefault();
          if (!busy && name.trim() && address.trim()) void save(failedTest);
        }}
      >
        <h1 className="font-heading text-xl font-semibold">{t(server ? "settings.connectors.allSettings" : "settings.connectors.custom")}</h1>
        <FieldRow stacked id="server-name" label={t("settings.apiKeys.columnName")}>
          <Input id="server-name" value={name} disabled={busy} onChange={(event) => setName(event.target.value)} className="h-10 text-sm" />
        </FieldRow>
        {kindSwitch}
        <FieldRow stacked id="server-address" label={local ? "Program" : "MCP URL"}>
          <Input
            id="server-address"
            value={address}
            disabled={busy}
            spellCheck={false}
            placeholder={server ? undefined : "npx"}
            onBlur={() => void splitCommand()}
            onChange={(event) => change(setAddress)(event.target.value)}
            className="h-10 font-mono text-sm"
          />
        </FieldRow>
        {local && (
          <>
            <div className="grid gap-2">
              <ListHeading label="Arguments" add="Add argument" disabled={busy} onAdd={() => changeArgs([...args, newRow()])} />
              {args.map((row, index) => (
                <div key={row.id} className="flex items-center gap-2">
                  <Input
                    data-reload-snapshot-sensitive={true}
                    value={row.value}
                    disabled={busy}
                    aria-label={`Argument ${index + 1}`}
                    spellCheck={false}
                    className="font-mono text-sm"
                    onChange={(event) =>
                      changeArgs(args.map((other) => (other.id === row.id ? { ...row, value: event.target.value } : other)))}
                  />
                  <RemoveRow
                    label={`Remove argument ${index + 1}`}
                    disabled={busy}
                    onRemove={() => changeArgs(args.filter((other) => other.id !== row.id))}
                  />
                </div>
              ))}
            </div>
            <FieldRow stacked id="server-folder" label="Folder" description="The folder the program starts in. Optional.">
              <Input
                id="server-folder"
                value={folder}
                disabled={busy}
                spellCheck={false}
                placeholder="/path/to/folder"
                onChange={(event) => change(setFolder)(event.target.value)}
                className="h-10 font-mono text-sm"
              />
            </FieldRow>
          </>
        )}
        <div className="grid gap-2">
          <ListHeading label={words.label} add={words.add} disabled={busy} onAdd={() => changePairs([...pairs, newRow()])} />
          {pairs.map((row) => (
            <div key={row.id} className="flex items-center gap-2">
              <Input
                value={row.key}
                disabled={busy}
                aria-label={words.key}
                placeholder={words.key}
                spellCheck={false}
                className="h-10 flex-1 font-mono text-sm"
                onChange={(event) =>
                  changePairs(pairs.map((other) => (other.id === row.id ? { ...row, key: event.target.value } : other)))}
              />
              <div className="min-w-0 flex-1" data-reload-snapshot-sensitive={true}>
                <SecretInput
                  id={row.id}
                  value={row.value}
                  placeholder={words.value}
                  onChange={(value) =>
                    changePairs(pairs.map((other) => (other.id === row.id ? { ...row, value } : other)))}
                />
              </div>
              <RemoveRow
                label={words.remove}
                disabled={busy}
                onRemove={() => changePairs(pairs.filter((other) => other.id !== row.id))}
              />
            </div>
          ))}
        </div>
        {!local && (
          <FieldRow label="Sign in with a browser (OAuth)">
            <Switch checked={useOauth} disabled={busy} onCheckedChange={change(setUseOauth)} aria-label="Sign in with a browser (OAuth)" />
          </FieldRow>
        )}
        {!local && useOauth && (
          <>
            <FieldRow stacked id="server-client-id" label="Client ID">
              <Input id="server-client-id" value={clientId} disabled={busy} spellCheck={false} onChange={(event) => setClientId(event.target.value)} className="h-10 font-mono text-sm" />
            </FieldRow>
            <FieldRow
              stacked
              id="server-client-secret"
              label={t("settings.connectors.secret")}
              description={server?.has_oauth_client_secret ? t("settings.connectors.saved") : undefined}
            >
              <SecretInput id="server-client-secret" value={clientSecret} onChange={setClientSecret} />
            </FieldRow>
            {server?.oauth_flow !== "web" && (
              <FieldRow stacked id="server-callback" label="Sign-in returns to">
                <Select value={callbackHost} onValueChange={(value) => setCallbackHost(value as McpOauthCallbackHost)}>
                  <SelectTrigger id="server-callback" className="h-10 w-full text-sm" disabled={busy}>
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="127.0.0.1">127.0.0.1</SelectItem>
                    <SelectItem value="localhost">localhost</SelectItem>
                  </SelectContent>
                </Select>
              </FieldRow>
            )}
          </>
        )}
        {server && (
          <McpImageMappings
            serverId={server.id}
            value={images}
            onChange={setImages}
            disabled={busy}
            connectionUnsaved={edited}
          />
        )}
        {error && <ConnectorError>{error}</ConnectorError>}
        <div className="flex justify-end gap-2">
          <Button type="button" variant="outline" size="sm" onClick={onBack} disabled={saving}>
            {t("common.cancel")}
          </Button>
          <Button type="submit" variant="primary" size="sm" disabled={busy || !name.trim() || !address.trim()}>
            {busy && <Spinner className="size-3.5" data-icon="inline-start" />}
            {failedTest ? t("settings.connectors.saveAnyway") : server ? t("common.save") : t("settings.connectors.add")}
          </Button>
        </div>
      </form>
    </div>
  );
}
