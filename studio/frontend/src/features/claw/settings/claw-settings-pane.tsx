// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Alert02Icon, CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, type ReactNode, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { type McpServerConfig, listMcpServers, useMcpServersDialogStore } from "@/features/chat";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useClawLifecycle } from "../chat/use-claw-lifecycle";
import { useClawView } from "../chat/use-claw-view";
import { ClawModelPicker, ClawZonePicker } from "../pickers";
import { useClawStore } from "../store";
import type { ClawSettings, DeepPartial } from "../types";
import { ClawAccessSelect } from "./access-select";
import { BARE_SELECT, SettingsRow, SettingsSection } from "./settings-ui";
import { TelegramSection } from "./telegram-section";
import { type SaveState, useClawSettings } from "./use-claw-settings";

type Save = (patch: DeepPartial<ClawSettings>) => Promise<boolean>;

/** A number saved when it is left or entered, kept within its range. */
function NumberField({
  value,
  min,
  max,
  onSave,
  label,
  suffix,
}: {
  value: number;
  min: number;
  max: number;
  onSave: (value: number) => void;
  label: string;
  suffix?: string;
}): ReactElement {
  const [draft, setDraft] = useState(String(value));
  // A saved value (here or from another tab) replaces the draft.
  const [shown, setShown] = useState(value);
  if (shown !== value) {
    setShown(value);
    setDraft(String(value));
  }
  const commit = () => {
    const parsed = Math.round(Number(draft));
    if (!Number.isFinite(parsed)) {
      setDraft(String(value));
      return;
    }
    const clamped = Math.min(max, Math.max(min, parsed));
    setDraft(String(clamped));
    if (clamped !== value) onSave(clamped);
  };
  return (
    <span className="flex items-center gap-2 text-ui-15 text-muted-foreground">
      <Input
        type="number"
        inputMode="numeric"
        min={min}
        max={max}
        value={draft}
        aria-label={label}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === "Enter") (event.target as HTMLInputElement).blur();
        }}
        className="h-9 w-20 rounded-full text-center tabular-nums"
      />
      {suffix}
    </span>
  );
}

function Choice<T extends string>({
  value,
  options,
  onChange,
  label,
}: {
  value: T;
  options: { value: T; label: string }[];
  onChange: (value: T) => void;
  label: string;
}): ReactElement {
  return (
    <Select value={value} onValueChange={(next) => onChange(next as T)}>
      <SelectTrigger className={BARE_SELECT} aria-label={label}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent align="end">
        {options.map((option) => (
          <SelectItem key={option.value} value={option.value}>
            {option.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

function SaveBadge({ state }: { state: SaveState }): ReactElement | null {
  const t = useT();
  if (state.state === "saving") return <Spinner className="size-3.5" />;
  if (state.state === "saved") {
    return (
      <span className="flex items-center gap-1 text-ui-12 text-muted-foreground">
        <HugeiconsIcon icon={CheckmarkCircle02Icon} strokeWidth={1.75} className="size-3.5" />
        {t("claw.settings.saved")}
      </span>
    );
  }
  if (state.state === "error") {
    return (
      <span className="max-w-md truncate text-ui-12 text-destructive" title={state.error}>
        {t("claw.settings.saveFailed")}: {state.error}
      </span>
    );
  }
  return null;
}

/** The claw's settings, saved as they change: they apply from its next reply. */
export function ClawSettingsPane(): ReactElement {
  const t = useT();
  const { settings, loadError, save, saveState } = useClawSettings();
  const status = useClawStore((state) => state.status);
  const { busy, start, stop } = useClawLifecycle();
  const [now] = useState(() => Date.now());
  if (!settings) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-ui-14 text-muted-foreground">
        {loadError ?? <Spinner className="size-5" />}
      </div>
    );
  }
  const running = Boolean(status?.running);
  const since = status?.started_at
    ? new Date(status.started_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : "";
  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-8 px-5 pb-16 font-heading sm:px-8" data-claw-pane="settings">
      <div className="flex h-5 items-center justify-end">
        <SaveBadge state={saveState} />
      </div>
      <SettingsSection title={t("claw.settings.claw.label")}>
        <SettingsRow
          label={
            running
              ? status?.controller === "cli"
                ? t("claw.settings.claw.runningSinceCli", { time: since })
                : t("claw.settings.claw.runningSince", { time: since })
              : t("claw.settings.claw.stopped")
          }
        >
          {running ? (
            <Button size="sm" variant="muted" disabled={busy !== null} onClick={() => void stop()}>
              {t("claw.actions.stop")}
            </Button>
          ) : (
            <Button size="sm" variant="primary" disabled={busy !== null} onClick={() => void start()}>
              {t("claw.actions.start")}
            </Button>
          )}
        </SettingsRow>
        <SettingsRow label={t("claw.settings.claw.keepRunning")}>
          <Switch
            checked={settings.enabled}
            onCheckedChange={(checked) => void save({ enabled: checked })}
            aria-label={t("claw.settings.claw.keepRunning")}
          />
        </SettingsRow>
        <SettingsRow label={t("claw.settings.model.label")} hint={t("claw.settings.model.hint")}>
          <div className="flex min-w-0 max-w-full items-center justify-end [&>button:first-child]:min-w-0">
            <ClawModelPicker value={settings.model} onChange={(model) => void save({ model })} />
          </div>
        </SettingsRow>
        <SettingsRow label={t("claw.settings.access.label")} hint={t("claw.settings.access.applies")}>
          <ClawAccessSelect value={settings.access} onChange={(access) => void save({ access })} />
        </SettingsRow>
        <SettingsRow label={t("claw.settings.timezone.label")}>
          <ClawZonePicker
            value={settings.timezone}
            onChange={(timezone) => void save({ timezone })}
            disabled={false}
            now={now}
            className={BARE_SELECT}
          />
        </SettingsRow>
      </SettingsSection>
      <ApprovalsSection settings={settings} save={save} />
      <McpSection settings={settings} save={save} />
      <SettingsSection title={t("claw.settings.browser.label")}>
        <SettingsRow label={t("claw.settings.browser.chat")} description={t("claw.settings.browser.hint")}>
          <Switch
            checked={settings.browser.chat}
            onCheckedChange={(checked) => void save({ browser: { chat: checked } })}
            aria-label={t("claw.settings.browser.chat")}
          />
        </SettingsRow>
        <SettingsRow label={t("claw.settings.browser.jobs")}>
          <Switch
            checked={settings.browser.jobs}
            onCheckedChange={(checked) => void save({ browser: { jobs: checked } })}
            aria-label={t("claw.settings.browser.jobs")}
          />
        </SettingsRow>
      </SettingsSection>
      <TelegramSection settings={settings} save={save} />
      <HeartbeatSection settings={settings} save={save} />
      <SettingsSection title={t("claw.settings.limits.label")}>
        <SettingsRow label={t("claw.settings.limits.toolCalls")}>
          <NumberField
            value={settings.chat.max_tool_calls}
            min={1}
            max={9999}
            label={t("claw.settings.limits.toolCalls")}
            onSave={(value) => void save({ chat: { max_tool_calls: value } })}
          />
        </SettingsRow>
        <SettingsRow label={t("claw.settings.limits.jobTime")}>
          <NumberField
            value={Math.round(settings.jobs.default_timeout_s / 60)}
            min={1}
            max={120}
            label={t("claw.settings.limits.jobTime")}
            suffix={t("claw.settings.limits.minutes")}
            onSave={(value) => void save({ jobs: { default_timeout_s: value * 60 } })}
          />
        </SettingsRow>
      </SettingsSection>
    </div>
  );
}

function ApprovalsSection({ settings, save }: { settings: ClawSettings; save: Save }): ReactElement {
  const t = useT();
  const askOrRefuse = [
    { value: "ask" as const, label: t("claw.settings.approvals.ask") },
    { value: "deny" as const, label: t("claw.settings.approvals.deny") },
  ];
  return (
    <SettingsSection title={t("claw.settings.approvals.label")}>
      <SettingsRow label={t("claw.settings.approvals.mode")} description={t("claw.settings.approvals.modeHint")}>
        <Choice
          value={settings.approvals.mode}
          label={t("claw.settings.approvals.mode")}
          onChange={(mode) => void save({ approvals: { mode } })}
          options={[
            { value: "risky", label: t("claw.settings.approvals.modeRisky") },
            { value: "all", label: t("claw.settings.approvals.modeAll") },
            { value: "never", label: t("claw.settings.approvals.modeNever") },
          ]}
        />
      </SettingsRow>
      <SettingsRow label={t("claw.settings.approvals.jobs")}>
        <Choice
          value={settings.approvals.jobs}
          label={t("claw.settings.approvals.jobs")}
          onChange={(jobs) => void save({ approvals: { jobs } })}
          options={askOrRefuse}
        />
      </SettingsRow>
      <SettingsRow label={t("claw.settings.approvals.heartbeat")}>
        <Choice
          value={settings.approvals.heartbeat}
          label={t("claw.settings.approvals.heartbeat")}
          onChange={(heartbeat) => void save({ approvals: { heartbeat } })}
          options={askOrRefuse}
        />
      </SettingsRow>
      <SettingsRow label={t("claw.settings.approvals.timeout")}>
        <NumberField
          value={settings.approvals.timeout_minutes}
          min={1}
          max={240}
          label={t("claw.settings.approvals.timeout")}
          suffix={t("claw.settings.approvals.minutes")}
          onSave={(value) => void save({ approvals: { timeout_minutes: value } })}
        />
      </SettingsRow>
    </SettingsSection>
  );
}

function McpSection({ settings, save }: { settings: ClawSettings; save: Save }): ReactElement {
  const t = useT();
  const [servers, setServers] = useState<McpServerConfig[] | null>(null);
  const [failed, setFailed] = useState(false);
  const dialogOpen = useMcpServersDialogStore((state) => state.open);
  useEffect(() => {
    if (dialogOpen) return;
    listMcpServers().then(setServers, () => setFailed(true));
  }, [dialogOpen]);
  const toggle = (list: "chat" | "jobs" | "trusted", id: string, on: boolean) => {
    const current = settings.mcp[list];
    const next = on ? [...new Set([...current, id])] : current.filter((entry) => entry !== id);
    void save({ mcp: { [list]: next } });
  };
  const manage = (
    <Button size="sm" variant="ghost" onClick={() => useMcpServersDialogStore.getState().setOpen(true)}>
      {t("claw.settings.mcp.manage")}
    </Button>
  );
  let body: ReactNode;
  if (failed) {
    body = <p className="px-5 py-4 text-ui-14 text-muted-foreground">{t("claw.settings.mcp.loadFailed")}</p>;
  } else if (servers === null) {
    body = (
      <div className="flex items-center justify-center p-4">
        <Spinner className="size-4" />
      </div>
    );
  } else if (servers.length === 0) {
    body = <p className="px-5 py-4 text-ui-14 text-muted-foreground">{t("claw.settings.mcp.none")}</p>;
  } else {
    body = (
      <div className="overflow-x-auto px-5 py-3">
        <table className="w-full text-ui-14" data-claw-mcp="">
          <thead>
            <tr className="text-left text-ui-12 text-muted-foreground">
              <th className="pb-2 font-medium">{t("claw.settings.mcp.server")}</th>
              <th className="w-16 pb-2 text-center font-medium">{t("claw.settings.mcp.chat")}</th>
              <th className="w-16 pb-2 text-center font-medium">{t("claw.settings.mcp.jobs")}</th>
              <th className="w-24 pb-2 text-center font-medium">{t("claw.settings.mcp.trusted")}</th>
            </tr>
          </thead>
          <tbody>
            {servers.map((server) => (
              <tr key={server.id} className="border-t border-border/50">
                <td className="py-2 pr-3">
                  <span className={cn("font-medium", !server.is_enabled && "text-muted-foreground")}>
                    {server.display_name}
                  </span>
                  {!server.is_enabled ? (
                    <span className="ml-2 text-ui-12 text-muted-foreground">{t("claw.settings.mcp.disabled")}</span>
                  ) : null}
                </td>
                {(["chat", "jobs", "trusted"] as const).map((list) => (
                  <td key={list} className="py-2">
                    <span className="flex justify-center">
                      <Checkbox
                        checked={settings.mcp[list].includes(server.id)}
                        onCheckedChange={(value) => toggle(list, server.id, value === true)}
                        aria-label={`${server.display_name}: ${t(`claw.settings.mcp.${list}`)}`}
                      />
                    </span>
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }
  return (
    <SettingsSection title={t("claw.settings.mcp.label")} aside={manage}>
      {body}
      <p className="flex items-start gap-2 px-5 py-3 text-ui-13 leading-snug text-amber-800 dark:text-amber-300" data-claw-mcp-warning="">
        <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="mt-0.5 size-4 shrink-0" />
        {t("claw.settings.mcp.warning")}
      </p>
    </SettingsSection>
  );
}

function HeartbeatSection({ settings, save }: { settings: ClawSettings; save: Save }): ReactElement {
  const t = useT();
  const { openConversation } = useClawView();
  return (
    <SettingsSection
      title={t("claw.settings.heartbeat.label")}
      aside={
        <Button
          size="sm"
          variant="ghost"
          onClick={() => {
            useClawStore.setState({ memoryFile: "HEARTBEAT.md" });
            openConversation(null, "memory");
          }}
        >
          {t("claw.settings.heartbeat.edit")}
        </Button>
      }
    >
      <SettingsRow label={t("claw.settings.heartbeat.label")}>
        <span className="flex items-center gap-3">
          <NumberField
            value={settings.heartbeat.every_minutes}
            min={5}
            max={1440}
            label={t("claw.settings.heartbeat.every")}
            suffix={t("claw.settings.heartbeat.minutes")}
            onSave={(value) => void save({ heartbeat: { every_minutes: value } })}
          />
          <Switch
            checked={settings.heartbeat.enabled}
            onCheckedChange={(checked) => void save({ heartbeat: { enabled: checked } })}
            aria-label={t("claw.settings.heartbeat.label")}
          />
        </span>
      </SettingsRow>
    </SettingsSection>
  );
}
