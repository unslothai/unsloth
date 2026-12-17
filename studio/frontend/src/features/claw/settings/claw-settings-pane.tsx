// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Alert02Icon, CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, type ReactNode, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { type McpServerConfig, listMcpServers, useMcpServersDialogStore } from "@/features/chat";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useClawView } from "../chat/use-claw-view";
import { ClawModelRow, ClawZonePicker } from "../pickers";
import { useClawStore } from "../store";
import type { ClawSettings, DeepPartial } from "../types";
import { ClawAccessChoice } from "./access-select";
import { BARE_SELECT, ChoiceRow, SettingsRow, SettingsSection } from "./settings-ui";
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

function scrollBehavior(): ScrollBehavior {
  return window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
}

/** Scrolls to the section a link asked for (useClawView's openSettings) once the pane shows it,
 * and highlights its heading as Studio's settings search does. */
function useShowSettingsSection(loaded: boolean): void {
  const section = useClawStore((state) => state.settingsSection);
  useEffect(() => {
    if (!section || !loaded) return;
    const show = (): boolean => {
      const target = document.querySelector<HTMLElement>(
        `[data-claw-settings-section="${section}"]`,
      );
      if (!target) return false;
      useClawStore.setState({ settingsSection: null });
      target.scrollIntoView({ block: "start", behavior: scrollBehavior() });
      const heading = target.querySelector<HTMLElement>("[data-claw-settings-heading]");
      if (heading) {
        heading.classList.remove("settings-search-hit");
        // Restarts the animation when the same section is asked for again.
        void heading.offsetWidth;
        heading.classList.add("settings-search-hit");
        // Not tied to this effect, which ends as the request is cleared just above.
        window.setTimeout(() => heading.classList.remove("settings-search-hit"), 1600);
      }
      return true;
    };
    // A section can render after the settings (Telegram waits for the status).
    const observer = new MutationObserver(() => {
      if (show()) observer.disconnect();
    });
    const frame = window.requestAnimationFrame(() => {
      if (!show()) observer.observe(document.body, { childList: true, subtree: true });
    });
    const giveUp = window.setTimeout(() => {
      observer.disconnect();
      if (useClawStore.getState().settingsSection === section) {
        useClawStore.setState({ settingsSection: null });
      }
    }, 5000);
    return () => {
      window.cancelAnimationFrame(frame);
      window.clearTimeout(giveUp);
      observer.disconnect();
    };
  }, [section, loaded]);
}

/** The claw's settings, saved as they change: they apply from its next reply. */
export function ClawSettingsPane(): ReactElement {
  const t = useT();
  const { settings, loadError, save, saveState } = useClawSettings();
  const status = useClawStore((state) => state.status);
  const [now] = useState(() => Date.now());
  useShowSettingsSection(settings !== null);
  if (!settings) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-ui-14 text-muted-foreground">
        {loadError ?? <Spinner className="size-5" />}
      </div>
    );
  }
  const name = status?.name || t("claw.defaultName");
  const running = Boolean(status?.running);
  const since = status?.started_at
    ? new Date(status.started_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
    : "";
  const state = running
    ? status?.controller === "cli"
      ? t("claw.settings.claw.runningSinceCli", { time: since })
      : t("claw.settings.claw.runningSince", { time: since })
    : t("claw.settings.claw.stopped");
  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-8 px-5 pb-16 font-heading sm:px-8" data-claw-pane="settings">
      <div className="flex min-h-5 flex-wrap items-center justify-between gap-x-4 gap-y-1 px-1 text-ui-13 text-muted-foreground" data-claw-save-state="">
        <span>{t("claw.settings.autosave")}</span>
        <SaveBadge state={saveState} />
      </div>
      <SettingsSection
        title={t("claw.settings.claw.label")}
        anchor="claw"
        aside={<span className="text-ui-13 text-muted-foreground" data-claw-run-state="">{state}</span>}
      >
        <SettingsRow
          label={t("claw.settings.claw.keepRunning", { name })}
          description={t("claw.settings.claw.keepRunningHint")}
        >
          <Switch
            checked={settings.enabled}
            onCheckedChange={(checked) => void save({ enabled: checked })}
            aria-label={t("claw.settings.claw.keepRunning", { name })}
          />
        </SettingsRow>
        <ClawModelRow name={name} value={settings.model} onChange={(model) => void save({ model })} />
        <SettingsRow label={t("claw.settings.timezone.label")} description={t("claw.settings.timezone.hint")}>
          <ClawZonePicker
            value={settings.timezone}
            onChange={(timezone) => void save({ timezone })}
            disabled={false}
            now={now}
            className={BARE_SELECT}
          />
        </SettingsRow>
      </SettingsSection>
      <ApprovalsSection settings={settings} save={save} name={name} />
      <McpSection settings={settings} save={save} name={name} />
      <SettingsSection title={t("claw.settings.browser.label")}>
        <p className="px-5 pt-3.5 pb-1 text-ui-13 leading-snug text-muted-foreground">
          {t("claw.settings.browser.intro", { name })}
        </p>
        <SettingsRow label={t("claw.settings.browser.chat")} description={t("claw.settings.browser.chatHint")}>
          <Switch
            checked={settings.browser.chat}
            onCheckedChange={(checked) => void save({ browser: { chat: checked } })}
            aria-label={t("claw.settings.browser.chat")}
          />
        </SettingsRow>
        <SettingsRow label={t("claw.settings.browser.jobs")} description={t("claw.settings.browser.jobsHint")}>
          <Switch
            checked={settings.browser.jobs}
            onCheckedChange={(checked) => void save({ browser: { jobs: checked } })}
            aria-label={t("claw.settings.browser.jobs")}
          />
        </SettingsRow>
      </SettingsSection>
      <TelegramSection settings={settings} save={save} />
      <SettingsSection title={t("claw.settings.limits.label")}>
        <SettingsRow
          label={t("claw.settings.limits.toolCalls")}
          description={t("claw.settings.limits.toolCallsHint", { name })}
        >
          <NumberField
            value={settings.chat.max_tool_calls}
            min={1}
            max={9999}
            label={t("claw.settings.limits.toolCalls")}
            onSave={(value) => void save({ chat: { max_tool_calls: value } })}
          />
        </SettingsRow>
        <SettingsRow label={t("claw.settings.limits.jobTime")} description={t("claw.settings.limits.jobTimeHint")}>
          <NumberField
            value={Math.round(settings.jobs.default_timeout_s / 60)}
            min={1}
            max={120}
            label={t("claw.settings.limits.jobTime")}
            onSave={(value) => void save({ jobs: { default_timeout_s: value * 60 } })}
          />
        </SettingsRow>
      </SettingsSection>
    </div>
  );
}

function ApprovalsSection({
  settings,
  save,
  name,
}: {
  settings: ClawSettings;
  save: Save;
  name: string;
}): ReactElement {
  const t = useT();
  const { openConversation } = useClawView();
  const recommended = t("claw.settings.recommended");
  return (
    <SettingsSection title={t("claw.settings.approvals.label")} anchor="approvals">
      <ClawAccessChoice value={settings.access} onChange={(access) => void save({ access })} />
      <ChoiceRow
        name="mode"
        label={t("claw.settings.approvals.mode")}
        value={settings.approvals.mode}
        recommendedLabel={recommended}
        onChange={(mode) => void save({ approvals: { mode } })}
        footnote={t("claw.settings.approvals.modeHint")}
        options={[
          {
            value: "risky",
            label: t("claw.settings.approvals.modeRisky"),
            description: t("claw.settings.approvals.modeRiskyHint"),
            recommended: true,
          },
          {
            value: "all",
            label: t("claw.settings.approvals.modeAll"),
            description: t("claw.settings.approvals.modeAllHint", { name }),
          },
          {
            value: "never",
            label: t("claw.settings.approvals.modeNever"),
            description: t("claw.settings.approvals.modeNeverHint"),
          },
        ]}
      />
      <ChoiceRow
        name="jobs"
        label={t("claw.settings.approvals.jobs")}
        value={settings.approvals.jobs}
        recommendedLabel={recommended}
        onChange={(jobs) => void save({ approvals: { jobs } })}
        options={[
          {
            value: "ask",
            label: t("claw.settings.approvals.ask"),
            description: t("claw.settings.approvals.askJobHint"),
            recommended: true,
          },
          {
            value: "deny",
            label: t("claw.settings.approvals.deny"),
            description: t("claw.settings.approvals.denyJobHint"),
          },
        ]}
      />
      <ChoiceRow
        name="heartbeat"
        label={t("claw.settings.approvals.heartbeat")}
        aside={
          <button
            type="button"
            onClick={() => openConversation(null, "jobs")}
            className="text-ui-13 text-muted-foreground underline underline-offset-2 hover:text-foreground"
          >
            {t("claw.settings.approvals.heartbeatLink")}
          </button>
        }
        value={settings.approvals.heartbeat}
        recommendedLabel={recommended}
        onChange={(heartbeat) => void save({ approvals: { heartbeat } })}
        options={[
          {
            value: "ask",
            label: t("claw.settings.approvals.ask"),
            description: t("claw.settings.approvals.askHeartbeatHint"),
          },
          {
            value: "deny",
            label: t("claw.settings.approvals.deny"),
            description: t("claw.settings.approvals.denyHeartbeatHint", {
              minutes: settings.heartbeat.every_minutes,
            }),
            recommended: true,
          },
        ]}
      />
      <SettingsRow
        label={t("claw.settings.approvals.timeout")}
        description={t("claw.settings.approvals.timeoutHint")}
      >
        <NumberField
          value={settings.approvals.timeout_minutes}
          min={1}
          max={240}
          label={t("claw.settings.approvals.timeout")}
          onSave={(value) => void save({ approvals: { timeout_minutes: value } })}
        />
      </SettingsRow>
    </SettingsSection>
  );
}

function McpSection({
  settings,
  save,
  name,
}: {
  settings: ClawSettings;
  save: Save;
  name: string;
}): ReactElement {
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
  const openDialog = () => useMcpServersDialogStore.getState().setOpen(true);
  const manage = (
    <Button size="sm" variant="ghost" onClick={openDialog}>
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
    body = (
      <div className="flex flex-wrap items-center justify-between gap-3 px-5 py-4">
        <p className="text-ui-14 text-muted-foreground">{t("claw.settings.mcp.none")}</p>
        <Button size="sm" variant="outline" onClick={openDialog}>
          {t("claw.settings.mcp.add")}
        </Button>
      </div>
    );
  } else {
    body = (
      <div className="flex flex-col gap-2 px-5 py-3">
        <div className="overflow-x-auto">
          <table className="w-full text-ui-14" data-claw-mcp="">
            <thead>
              <tr className="text-left text-ui-12 text-muted-foreground">
                <th className="pb-2 font-medium">{t("claw.settings.mcp.server")}</th>
                <th className="w-20 pb-2 text-center font-medium">{t("claw.settings.mcp.chat")}</th>
                <th className="w-20 pb-2 text-center font-medium">{t("claw.settings.mcp.jobs")}</th>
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
        <p className="text-ui-13 leading-snug text-muted-foreground">{t("claw.settings.mcp.columnsHint")}</p>
      </div>
    );
  }
  return (
    <SettingsSection title={t("claw.settings.mcp.label")} aside={manage}>
      <p className="px-5 pt-3.5 pb-1 text-ui-13 leading-snug text-muted-foreground">
        {t("claw.settings.mcp.intro", { name })}
      </p>
      {body}
      <p className="flex items-start gap-2 px-5 py-3 text-ui-13 leading-snug text-amber-800 dark:text-amber-300" data-claw-mcp-warning="">
        <HugeiconsIcon icon={Alert02Icon} strokeWidth={1.75} className="mt-0.5 size-4 shrink-0" />
        {t("claw.settings.mcp.warning", { name })}
      </p>
    </SettingsSection>
  );
}
