// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { type KeyboardEvent, useEffect, useState } from "react";
import {
  AUTO_SWITCH_UPDATED_EVENT,
  type OpenAIAutoSwitchSettings,
  type OpenAIAutoSwitchUpdate,
  loadOpenAIAutoSwitchSettings,
  updateOpenAIAutoSwitchSettings,
} from "../api/openai-auto-switch";
import { useServerSetting } from "../hooks/use-server-setting";
import { SettingsRow } from "./settings-row";
import { SettingsSection } from "./settings-section";

// Mirrors MIN_AUTO_UNLOAD_IDLE_SECONDS in the backend settings store.
export const MIN_IDLE_SECONDS = 60;

export const parseIdleSeconds = (draft: string): number | null => {
  if (!draft.trim()) {
    return null;
  }
  const parsed = Number(draft);
  if (!Number.isInteger(parsed)) {
    return null;
  }
  return parsed === 0 || parsed >= MIN_IDLE_SECONDS ? parsed : null;
};

// Chromium still delivers keydown to a focused input once it turns disabled.
const saveOnEnter =
  (save: () => void, disabled: boolean) =>
  (event: KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter" && !event.nativeEvent.isComposing && !disabled) {
      save();
    }
  };

const IDLE_UNLOAD = {
  chat: {
    label: "settings.general.modelAutoSwitch.idleUnload",
    description: "settings.general.modelAutoSwitch.idleUnloadDescription",
    ariaLabel: "settings.general.modelAutoSwitch.idleSecondsAriaLabel",
    seconds: "autoUnloadIdleSeconds",
    active: "idleUnloadActive",
  },
  media: {
    label: "settings.general.modelAutoSwitch.mediaIdleUnload",
    description: "settings.resources.modelMemory.mediaIdleUnloadDescription",
    ariaLabel: "settings.general.modelAutoSwitch.mediaIdleSecondsAriaLabel",
    seconds: "mediaAutoUnloadIdleSeconds",
    active: "mediaIdleUnloadActive",
  },
} as const;

type IdleUnloadKind = keyof typeof IDLE_UNLOAD;

const idleUnloadPaused = (
  settings: OpenAIAutoSwitchSettings | null,
  kind: IdleUnloadKind,
): boolean =>
  settings !== null &&
  settings[IDLE_UNLOAD[kind].seconds] > 0 &&
  !settings[IDLE_UNLOAD[kind].active];

export function IdleUnloadRow({
  kind,
  draftSeconds,
  onDraftChange,
  onSave,
  settings,
  isSaving,
  error,
}: {
  kind: IdleUnloadKind;
  draftSeconds: string;
  onDraftChange: (value: string) => void;
  onSave: () => void;
  settings: OpenAIAutoSwitchSettings | null;
  isSaving: boolean;
  error: string | null;
}) {
  const t = useT();
  const disabled = !settings || isSaving;
  return (
    <SettingsRow
      label={t(IDLE_UNLOAD[kind].label)}
      description={t(IDLE_UNLOAD[kind].description)}
      below={
        error ? (
          <span className="max-w-[calc(260px*var(--ui-space-scale,1))] text-right text-xs text-destructive">
            {error}
          </span>
        ) : idleUnloadPaused(settings, kind) ? (
          <span className="max-w-[calc(260px*var(--ui-space-scale,1))] text-right text-xs text-muted-foreground">
            {t("settings.general.modelAutoSwitch.mediaIdlePaused")}
          </span>
        ) : null
      }
    >
      <div className="flex items-center gap-2">
        <div className="flex items-center gap-1.5">
          <Input
            type="number"
            min={0}
            step={1}
            value={draftSeconds}
            aria-label={t(IDLE_UNLOAD[kind].ariaLabel)}
            disabled={disabled}
            onChange={(event) => onDraftChange(event.target.value)}
            onKeyDown={saveOnEnter(onSave, disabled)}
            className="h-control w-24"
          />
          <span className="text-xs font-medium text-muted-foreground">s</span>
        </div>
        <Button
          variant="outline"
          size="sm"
          disabled={disabled}
          onClick={onSave}
        >
          {isSaving ? t("common.saving") : t("common.save")}
        </Button>
      </div>
    </SettingsRow>
  );
}

export function IdleUnloadSetting({
  kind,
  residencyKey,
}: { kind: IdleUnloadKind; residencyKey?: unknown }) {
  const t = useT();
  const { settings, error, setError, saving, save } = useServerSetting({
    reloadKey: residencyKey,
    load: loadOpenAIAutoSwitchSettings,
    loadError: t("settings.general.modelAutoSwitch.loadError"),
    saveError: t("settings.general.modelAutoSwitch.saveError"),
  });
  const [edit, setEdit] = useState<string | null>(null);
  const draft = edit ?? String(settings?.[IDLE_UNLOAD[kind].seconds] ?? 0);

  const handleSave = async () => {
    const seconds = parseIdleSeconds(draft);
    if (seconds === null) {
      setError(t("settings.general.modelAutoSwitch.idleError"));
      return;
    }
    const saved = await save(() =>
      updateOpenAIAutoSwitchSettings({ [IDLE_UNLOAD[kind].seconds]: seconds }),
    );
    if (!saved) return;
    setEdit(null);
    window.dispatchEvent(new Event(AUTO_SWITCH_UPDATED_EVENT));
  };

  return (
    <IdleUnloadRow
      kind={kind}
      draftSeconds={draft}
      onDraftChange={setEdit}
      onSave={() => void handleSave()}
      settings={settings}
      isSaving={saving}
      error={error}
    />
  );
}

// Also shown in the Images / Video API section; each copy reloads when the other saves.

export function MediaAutoSwitchRow() {
  const t = useT();
  const [settings, setSettings] = useState<OpenAIAutoSwitchSettings | null>(
    null,
  );
  const [isSaving, setIsSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = () =>
      void loadOpenAIAutoSwitchSettings()
        .then((loaded) => {
          if (!cancelled) setSettings(loaded);
        })
        .catch(() => undefined);
    load();
    window.addEventListener(AUTO_SWITCH_UPDATED_EVENT, load);
    return () => {
      cancelled = true;
      window.removeEventListener(AUTO_SWITCH_UPDATED_EVENT, load);
    };
  }, []);

  const toggle = async (mediaAutoSwitchModel: boolean) => {
    if (!settings) return;
    setIsSaving(true);
    setError(null);
    try {
      setSettings(
        await updateOpenAIAutoSwitchSettings({
          enabled: settings.enabled,
          mediaAutoSwitchModel,
        }),
      );
      window.dispatchEvent(new Event(AUTO_SWITCH_UPDATED_EVENT));
    } catch (saveError) {
      setError(
        saveError instanceof Error
          ? saveError.message
          : t("settings.general.modelAutoSwitch.saveError"),
      );
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <SettingsRow
      label={t("settings.general.modelAutoSwitch.mediaEnable")}
      description={t("settings.general.modelAutoSwitch.mediaEnableDescription")}
      below={
        error ? (
          <span className="text-right text-xs text-destructive">{error}</span>
        ) : null
      }
    >
      <Switch
        checked={settings?.mediaAutoSwitchModel ?? false}
        disabled={!settings || isSaving}
        onCheckedChange={(on) => void toggle(on)}
        aria-label={t("settings.general.modelAutoSwitch.mediaEnable")}
      />
    </SettingsRow>
  );
}

// `compact`: the API monitor's copy, which sits under its own "Multiple models" row, so no heading.
export function ModelAutoSwitchSection({
  compact = false,
}: { compact?: boolean } = {}) {
  const t = useT();
  const [settings, setSettings] = useState<OpenAIAutoSwitchSettings | null>(
    null,
  );
  const [idleEdit, setIdleEdit] = useState<string | null>(null);
  const draftIdleSeconds = idleEdit ?? String(settings?.autoUnloadIdleSeconds ?? 0);
  const [error, setError] = useState<string | null>(null);
  const [isSaving, setIsSaving] = useState(false);

  useEffect(() => {
    let cancelled = false;
    void loadOpenAIAutoSwitchSettings()
      .then((loaded) => {
        if (cancelled) return;
        setSettings(loaded);
        setError(null);
      })
      .catch((loadError) => {
        if (cancelled) return;
        setError(
          loadError instanceof Error
            ? loadError.message
            : t("settings.general.modelAutoSwitch.loadError"),
        );
      });
    const reload = () =>
      void loadOpenAIAutoSwitchSettings()
        .then((loaded) => {
          if (!cancelled) setSettings(loaded);
        })
        .catch(() => undefined);
    window.addEventListener(AUTO_SWITCH_UPDATED_EVENT, reload);
    return () => {
      cancelled = true;
      window.removeEventListener(AUTO_SWITCH_UPDATED_EVENT, reload);
    };
  }, [t]);

  // Other rows must preserve the unsaved idle-seconds draft.
  const persist = async (
    update: OpenAIAutoSwitchUpdate,
    { syncDraft = false }: { syncDraft?: boolean } = {},
  ) => {
    setIsSaving(true);
    setError(null);
    try {
      const saved = await updateOpenAIAutoSwitchSettings(update);
      setSettings(saved);
      window.dispatchEvent(new Event(AUTO_SWITCH_UPDATED_EVENT));
      if (syncDraft) {
        setIdleEdit(null);
      }
    } catch (saveError) {
      setError(
        saveError instanceof Error
          ? saveError.message
          : t("settings.general.modelAutoSwitch.saveError"),
      );
    } finally {
      setIsSaving(false);
    }
  };

  const handleSaveIdle = () => {
    const idleSeconds = parseIdleSeconds(draftIdleSeconds);
    if (idleSeconds === null) {
      setError(t("settings.general.modelAutoSwitch.idleError"));
      return;
    }
    void persist({ autoUnloadIdleSeconds: idleSeconds }, { syncDraft: true });
  };

  const handleKeepKvToggle = (keepKv: boolean) => {
    if (!settings) return;
    void persist({ enabled: settings.enabled, autoUnloadKeepKv: keepKv });
  };

  const handleAutoDownloadToggle = (autoDownload: boolean) => {
    if (!settings) return;
    void persist({
      enabled: settings.enabled,
      autoDownloadModel: autoDownload,
    });
  };

  const handleMediaAutoSwitchToggle = (mediaAutoSwitch: boolean) => {
    if (!settings) return;
    void persist({
      enabled: settings.enabled,
      mediaAutoSwitchModel: mediaAutoSwitch,
    });
  };

  const handleApiOnlyToggle = (apiOnly: boolean) => {
    if (!settings) return;
    void persist({ enabled: settings.enabled, autoUnloadApiOnly: apiOnly });
  };

  const idleDisabled = !settings || isSaving;
  const idleDirty =
    settings !== null && parseIdleSeconds(draftIdleSeconds) !== settings.autoUnloadIdleSeconds;

  return (
    <SettingsSection
      title={t("settings.general.modelAutoSwitch.sectionTitle")}
      hideHeading={compact}
    >
      <SettingsRow
        label={t("settings.general.modelAutoSwitch.enable")}
        description={t("settings.general.modelAutoSwitch.enableDescription")}
      >
        <Switch
          checked={settings?.enabled ?? false}
          disabled={!settings || isSaving}
          onCheckedChange={(enabled) => void persist({ enabled })}
        />
      </SettingsRow>
      <SettingsRow
        label={t("settings.general.modelAutoSwitch.autoDownload")}
        description={t(
          "settings.general.modelAutoSwitch.autoDownloadDescription",
        )}
      >
        <Switch
          checked={settings?.autoDownloadModel ?? false}
          disabled={!settings?.enabled || isSaving}
          onCheckedChange={handleAutoDownloadToggle}
        />
      </SettingsRow>
      <SettingsRow
        label={t("settings.general.modelAutoSwitch.idleUnload")}
        description={t(
          "settings.general.modelAutoSwitch.idleUnloadDescription",
        )}
        below={
          error ? (
            <span className="max-w-[calc(260px*var(--ui-space-scale,1))] text-right text-xs text-destructive">
              {error}
            </span>
          ) : idleDirty && !isSaving ? (
            <span className="max-w-[calc(260px*var(--ui-space-scale,1))] text-right text-xs text-muted-foreground">
              {t("settings.general.modelAutoSwitch.idleUnsaved")}
            </span>
          ) : idleUnloadPaused(settings, "chat") ? (
            <span className="max-w-[calc(260px*var(--ui-space-scale,1))] text-right text-xs text-muted-foreground">
              {t("settings.general.modelAutoSwitch.mediaIdlePaused")}
            </span>
          ) : null
        }
      >
        <div className="flex items-center gap-2">
          <div className={cn("flex items-center gap-1.5", compact && "relative")}>
            <Input
              type="number"
              min={0}
              step={1}
              value={draftIdleSeconds}
              aria-label={t(
                "settings.general.modelAutoSwitch.idleSecondsAriaLabel",
              )}
              disabled={idleDisabled}
              onChange={(event) => {
                const value = event.target.value;
                setIdleEdit(value === String(settings?.autoUnloadIdleSeconds) ? null : value);
              }}
              onKeyDown={saveOnEnter(handleSaveIdle, idleDisabled)}
              className={cn("h-control w-24", compact && "pr-7")}
            />
            <span
              className={cn(
                "text-xs font-medium text-muted-foreground",
                compact && "pointer-events-none absolute right-3",
              )}
            >
              s
            </span>
          </div>
          {!compact || idleDirty || isSaving ? (
            <Button
              variant="outline"
              size="sm"
              disabled={idleDisabled}
              onClick={handleSaveIdle}
            >
              {isSaving ? t("common.saving") : t("common.save")}
            </Button>
          ) : null}
        </div>
      </SettingsRow>
      <SettingsRow
        label={t("settings.general.modelAutoSwitch.mediaEnable")}
        description={t(
          "settings.general.modelAutoSwitch.mediaEnableDescription",
        )}
      >
        <Switch
          checked={settings?.mediaAutoSwitchModel ?? false}
          disabled={!settings || isSaving}
          onCheckedChange={handleMediaAutoSwitchToggle}
        />
      </SettingsRow>
      <SettingsRow
        label={t("settings.general.modelAutoSwitch.keepKv")}
        description={t("settings.general.modelAutoSwitch.keepKvDescription")}
      >
        <Switch
          aria-label={t("settings.general.modelAutoSwitch.keepKv")}
          checked={settings?.autoUnloadKeepKv ?? true}
          disabled={!settings || isSaving}
          onCheckedChange={handleKeepKvToggle}
        />
      </SettingsRow>
      {settings &&
      (settings.idleUnloadActive || settings.mediaAutoUnloadIdleSeconds > 0) ? (
        <SettingsRow
          label={t("settings.general.modelAutoSwitch.apiOnly")}
          description={t("settings.general.modelAutoSwitch.apiOnlyDescription")}
        >
          <Switch
            checked={settings.autoUnloadApiOnly}
            disabled={isSaving}
            onCheckedChange={handleApiOnlyToggle}
          />
        </SettingsRow>
      ) : null}
    </SettingsSection>
  );
}
