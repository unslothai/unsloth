// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ComponentProps,
  type ReactElement,
  type ReactNode,
  useEffect,
  useState,
} from "react";
import { Spinner } from "@/components/ui/spinner";
import { Switch } from "@/components/ui/switch";
import { useLocale, useT } from "@/i18n";
import { bold } from "@/lib/bold";
import { withTimeFormat } from "@/lib/time-format";
import { chooseChatView, chooseExpandThinking } from "../chat-view";
import { ClawZonePicker } from "../pickers";
import { useClawStore } from "../store";
import type { ClawSettings, DeepPartial } from "../types";
import { ClawPermissionList } from "./access-select";
import { NumberInput } from "./fields";
import { AgentMenuSection } from "./menu-section";
import { permissionOf, permissionSettings } from "./permission";
import {
  ChoiceRow,
  SELECT_TRIGGER,
  SettingsRow,
  SettingsSection,
} from "./settings-ui";
import { ModelSection } from "./model-section";
import { StudioSection } from "./studio-section";
import { TelegramSection } from "./telegram-section";
import { type SaveState, useClawSettings } from "./use-claw-settings";

type Save = (patch: DeepPartial<ClawSettings>) => Promise<boolean>;

function minuteUnit(locale: string): string {
  const parts = new Intl.NumberFormat(locale, {
    style: "unit",
    unit: "minute",
    unitDisplay: "short",
  }).formatToParts(1);
  return parts.find((part) => part.type === "unit")?.value ?? "min";
}

function NumberField({
  minutes,
  ...props
}: ComponentProps<typeof NumberInput> & { minutes?: boolean }): ReactElement {
  const locale = useLocale();
  const t = useT();
  return (
    <NumberInput
      {...props}
      className="w-full!"
      noneLabel={t("settings.general.downloads.speedLimitNoLimit")}
      title={`${props.min}–${props.max}`}
      unit={minutes ? minuteUnit(locale) : undefined}
    />
  );
}

export function SaveBadge({ state }: { state: SaveState }): ReactElement {
  const t = useT();
  const saving = state.state === "saving";
  return (
    <div
      className="pointer-events-none sticky bottom-4 z-20 flex h-0 items-end justify-center"
      role="status"
      data-claw-save-state={state.state}
    >
      {saving || state.state === "saved" ? (
        <span className="flex items-center gap-1.5 rounded-full bg-popover px-3 py-1.5 text-xs text-muted-foreground shadow-border">
          {saving ? (
            <Spinner className="size-3.5" />
          ) : (
            <HugeiconsIcon icon={CheckmarkCircle02Icon} strokeWidth={1.75} className="size-3.5" />
          )}
          {t(saving ? "claw.memory.saving" : "claw.settings.saved")}
        </span>
      ) : null}
    </div>
  );
}

function scrollBehavior(): ScrollBehavior {
  return window.matchMedia?.("(prefers-reduced-motion: reduce)").matches
    ? "auto"
    : "smooth";
}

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
      const heading = target.querySelector<HTMLElement>(".settings-heading");
      if (heading) {
        heading.classList.remove("settings-search-hit");
        void heading.offsetWidth;
        heading.classList.add("settings-search-hit");
        window.setTimeout(
          () => heading.classList.remove("settings-search-hit"),
          1600,
        );
      }
      return true;
    };
    const observer = new MutationObserver(() => {
      if (show()) observer.disconnect();
    });
    const frame = window.requestAnimationFrame(() => {
      if (!show())
        observer.observe(document.body, { childList: true, subtree: true });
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

export function ClawSettingsPane(): ReactElement {
  const { settings, loadError, save, saveState } = useClawSettings();
  useShowSettingsSection(settings !== null);
  if (!settings) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-sm text-muted-foreground">
        {loadError ?? <Spinner className="size-5" />}
      </div>
    );
  }
  return (
    <div
      className="mx-auto w-full max-w-[calc(44rem*var(--ui-space-scale,1))] @container px-6 pb-16"
      data-claw-pane="settings"
    >
      <div className="settings-page">
        <ClawSettingsSections settings={settings} save={save} />
      </div>
      <SaveBadge state={saveState} />
    </div>
  );
}

export function ClawSettingsSections({
  settings,
  save,
  library,
}: { settings: ClawSettings; save: Save; library?: ReactNode }): ReactElement {
  const t = useT();
  const status = useClawStore((state) => state.status);
  const [now] = useState(() => Date.now());
  const name = status?.name || t("claw.defaultName");
  const running = Boolean(status?.running);
  const since = status?.started_at
    ? new Date(status.started_at).toLocaleTimeString(
        [],
        withTimeFormat({ hour: "numeric", minute: "2-digit" }),
      )
    : "";
  const state = running
    ? status?.controller === "cli"
      ? t("claw.settings.claw.runningSinceCli", { time: since })
      : t("claw.settings.claw.runningSince", { time: since })
    : t("claw.settings.claw.stopped");
  return (
    <>
      {library}
      <SettingsSection
        title={t("settings.general.permissions.sectionTitle")}
        description={bold(t("claw.settings.access.agentOnly"))}
        anchor="approvals"
      >
        <ClawPermissionList
          value={permissionOf(settings)}
          onChange={(permission) => void save(permissionSettings(permission))}
        />
      </SettingsSection>
      <SettingsSection title={t("claw.settings.approvals.custom")} anchor="custom-permissions">
        <CustomPermissionRows settings={settings} save={save} />
      </SettingsSection>
      <ModelSection settings={settings} save={save} name={name} />
      <SettingsSection
        title={t("claw.settings.claw.label")}
        anchor="claw"
        aside={
          <span
            className="text-xs text-muted-foreground"
            data-claw-run-state=""
          >
            {state}
          </span>
        }
      >
        <SettingsRow label={t("claw.settings.claw.keepRunning", { name })}>
          <Switch
            checked={settings.enabled}
            onCheckedChange={(checked) => void save({ enabled: checked })}
            aria-label={t("claw.settings.claw.keepRunning", { name })}
          />
        </SettingsRow>
        <SettingsRow
          label={t("claw.settings.timezone.label")}
          description={t("claw.settings.timezone.hint")}
          field={true}
        >
          <ClawZonePicker
            value={settings.timezone}
            onChange={(timezone) => void save({ timezone })}
            disabled={false}
            now={now}
            className={SELECT_TRIGGER}
          />
        </SettingsRow>
      </SettingsSection>
      <StudioSection settings={settings} save={save} name={name} />
      <SettingsSection
        title={t("settings.chat.menu.webSearch")}
        description={t("claw.settings.web.intro")}
      >
        <SettingsRow label={t("claw.settings.browser.chat")}>
          <Switch
            checked={settings.web.chat}
            onCheckedChange={(checked) =>
              void save({ web: { chat: checked } })
            }
            aria-label={`${t("settings.chat.menu.webSearch")}: ${t("claw.settings.browser.chat")}`}
          />
        </SettingsRow>
        <SettingsRow
          label={t("claw.settings.browser.jobs")}
          hint={t("claw.settings.browser.jobsHint")}
        >
          <Switch
            checked={settings.web.jobs}
            onCheckedChange={(checked) =>
              void save({ web: { jobs: checked } })
            }
            aria-label={`${t("settings.chat.menu.webSearch")}: ${t("claw.settings.browser.jobs")}`}
          />
        </SettingsRow>
      </SettingsSection>
      <SettingsSection
        title={t("claw.settings.browser.label")}
        description={t("claw.settings.browser.intro", { name })}
      >
        <SettingsRow label={t("claw.settings.browser.chat")}>
          <Switch
            checked={settings.browser.chat}
            onCheckedChange={(checked) =>
              void save({ browser: { chat: checked } })
            }
            aria-label={t("claw.settings.browser.chat")}
          />
        </SettingsRow>
        <SettingsRow
          label={t("claw.settings.browser.jobs")}
          hint={t("claw.settings.browser.jobsHint")}
        >
          <Switch
            checked={settings.browser.jobs}
            onCheckedChange={(checked) =>
              void save({ browser: { jobs: checked } })
            }
            aria-label={t("claw.settings.browser.jobs")}
          />
        </SettingsRow>
      </SettingsSection>
      <TelegramSection settings={settings} save={save} />
      <SettingsSection title={t("settings.chat.groups.advanced.title")} anchor="advanced">
        <ChoiceRow
          name="view"
          label={t("claw.replies.view")}
          value={status?.chat_view ?? "simple"}
          recommendedLabel={t("claw.settings.recommended")}
          onChange={chooseChatView}
          options={[
            {
              value: "simple",
              label: t("studio.params.mode.simple"),
              description: t("claw.replies.viewSimple"),
              recommended: true,
            },
            {
              value: "advanced",
              label: t("studio.params.mode.advanced"),
              description: t("claw.replies.viewAdvanced"),
            },
          ]}
        />
        <SettingsRow label={t("claw.replies.expand")} description={t("claw.replies.expandHint")}>
          <Switch
            checked={Boolean(status?.expand_thinking)}
            onCheckedChange={chooseExpandThinking}
            aria-label={t("claw.replies.expand")}
          />
        </SettingsRow>
        <SettingsRow label={t("claw.settings.limits.toolCalls")} field={true}>
          <NumberField
            value={settings.chat.max_tool_calls}
            min={1}
            max={9999}
            none={9999}
            label={t("claw.settings.limits.toolCalls")}
            onSave={(value) => void save({ chat: { max_tool_calls: value } })}
          />
        </SettingsRow>
        <SettingsRow
          label={t("claw.settings.limits.jobTime")}
          description={t("claw.settings.limits.jobTimeHint")}
          field={true}
        >
          <NumberField
            minutes={true}
            value={Math.round(settings.jobs.default_timeout_s / 60)}
            min={1}
            max={120}
            none={0}
            label={t("claw.settings.limits.jobTime")}
            onSave={(value) =>
              void save({ jobs: { default_timeout_s: value * 60 } })
            }
          />
        </SettingsRow>
      </SettingsSection>
      <AgentMenuSection />
    </>
  );
}

function CustomPermissionRows({ settings, save }: { settings: ClawSettings; save: Save }): ReactElement {
  const t = useT();
  const recommended = t("claw.settings.recommended");
  const full = settings.access === "full";
  return (
    <>
      {/* The list above already sets this, except with full access. */}
      {full ? (
        <ChoiceRow
          name="mode"
          label={t("claw.settings.approvals.mode")}
          value={settings.approvals.mode}
          recommendedLabel={recommended}
          onChange={(mode) => void save({ approvals: { mode } })}
          options={[
            {
              value: "risky",
              label: t("claw.settings.approvals.modeRisky"),
              recommended: true,
            },
            {
              value: "all",
              label: t("claw.settings.approvals.modeAll"),
              description: t("claw.settings.approvals.modeAllHint"),
            },
            {
              value: "never",
              label: t("claw.settings.approvals.modeNever"),
              description: t("permissionMenu.descriptions.full"),
            },
          ]}
        />
      ) : null}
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
        value={settings.approvals.heartbeat}
        recommendedLabel={recommended}
        onChange={(heartbeat) => void save({ approvals: { heartbeat } })}
        options={[
          { value: "ask", label: t("claw.settings.approvals.ask") },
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
        field={true}
      >
        <NumberField
          minutes={true}
          value={settings.approvals.timeout_minutes}
          min={1}
          max={240}
          label={t("claw.settings.approvals.timeout")}
          onSave={(value) =>
            void save({ approvals: { timeout_minutes: value } })
          }
        />
      </SettingsRow>
    </>
  );
}
