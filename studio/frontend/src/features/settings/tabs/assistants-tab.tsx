// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { MessageCircleIcon, Settings01Icon } from "@/lib/hugeicons-derived";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { listCharacters } from "@/features/characters/api";
import {
  ASSISTANT_PREFERENCE_DEFAULTS,
  type NewAssistantDefaults,
  useAssistantPreferences,
} from "@/features/characters/assistant-preferences-store";
import {
  AssistantSamplingSettings,
  AssistantSettingsLayout,
  AssistantToolSettings,
  ThinkingPicker,
} from "@/features/characters/components/editor/assistant-defaults-editor";
import type { AssistantSettings, Character } from "@/features/characters/types";
import { type TranslationKey, useT } from "@/i18n";
import { AiBrain01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useState } from "react";
import { SettingsResetButton } from "../components/settings-reset-button";
import { SettingsRow } from "../components/settings-row";
import { SettingsSection } from "../components/settings-section";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";

export function AssistantsTab() {
  const t = useT();
  const prefs = useAssistantPreferences();
  const pristine =
    prefs.starters === ASSISTANT_PREFERENCE_DEFAULTS.starters &&
    prefs.modelHint === ASSISTANT_PREFERENCE_DEFAULTS.modelHint &&
    Object.keys(prefs.newDefaults).length === 0;

  const toggle = (
    key: "starters" | "modelHint",
    icon: IconSvgElement,
    label: TranslationKey,
    description: TranslationKey,
  ) => (
    <SettingsRow
      icon={<HugeiconsIcon icon={icon} strokeWidth={2} className="size-[calc(18px*var(--ui-space-scale,1))]" />}
      label={t(label)}
      description={t(description)}
    >
      <Switch aria-label={t(label)} checked={prefs[key]} onCheckedChange={(checked) => prefs.set({ [key]: checked })} />
    </SettingsRow>
  );

  const defaults: AssistantSettings = { ...prefs.newDefaults, emoji: "", starters: [] };
  const setDefaults = (next: AssistantSettings) => {
    const { emoji: _emoji, starters: _starters, preferredModel: _model, ...rest } = next;
    prefs.set({ newDefaults: rest as NewAssistantDefaults });
  };
  const editor = { assistant: defaults, onChange: setDefaults };

  return (
    <div className="settings-page">
      <header className="flex items-start justify-between gap-4">
        <h1 className="min-w-0 text-xl font-semibold font-heading">{t("settings.tabs.assistants")}</h1>
        <SettingsResetButton pristine={pristine} label={t("settings.assistants.reset")} onReset={prefs.reset} />
      </header>

      <SettingsSection title={t("settings.assistants.chatSection")}>
        {toggle("starters", MessageCircleIcon, "settings.assistants.starters", "settings.assistants.startersDescription")}
        {toggle("modelHint", AiBrain01Icon, "settings.assistants.modelHint", "settings.assistants.modelHintDescription")}
      </SettingsSection>

      <SettingsSection
        title={t("settings.assistants.newSection")}
        description={t("settings.assistants.newSectionDescription")}
      >
        <AssistantSettingsLayout.Provider value="settings">
          <div className="flex flex-col" data-testid="new-assistant-defaults">
            <AssistantToolSettings {...editor} />
            <ThinkingPicker {...editor} />
          </div>
        </AssistantSettingsLayout.Provider>
      </SettingsSection>

      <SettingsSection title={t("settings.assistants.samplingSection")}>
        <AssistantSettingsLayout.Provider value="settings">
          <AssistantSamplingSettings {...editor} />
        </AssistantSettingsLayout.Provider>
      </SettingsSection>

      <YourAssistants />
    </div>
  );
}

function YourAssistants() {
  const t = useT();
  const navigate = useNavigate();
  const [assistants, setAssistants] = useState<Character[] | null>(null);
  useEffect(() => {
    let live = true;
    listCharacters().then(
      (list) => live && setAssistants(list.filter((c) => Boolean(c.assistant))),
      () => live && setAssistants([]),
    );
    return () => {
      live = false;
    };
  }, []);
  const open = (to: "/assistants" | "/characters/$characterId/settings", characterId?: string) => {
    useSettingsDialogStore.getState().closeDialog();
    void (characterId ? navigate({ to: "/characters/$characterId/settings", params: { characterId } }) : navigate({ to }));
  };
  return (
    <SettingsSection
      title={t("settings.assistants.yoursSection")}
      description={t("settings.assistants.yoursSectionDescription")}
    >
      {assistants === null ? null : assistants.length === 0 ? (
        <SettingsRow label={t("settings.assistants.none")} description={t("settings.assistants.noneDescription")}>
          <Button size="sm" variant="outline" className="rounded-full" onClick={() => open("/assistants")}>
            {t("settings.assistants.openLibrary")}
          </Button>
        </SettingsRow>
      ) : (
        assistants.map((assistant) => (
          <SettingsRow
            key={assistant.id}
            label={`${assistant.assistant?.emoji ? `${assistant.assistant.emoji} ` : ""}${assistant.name}`}
            description={assistant.creatorNotes || undefined}
          >
            <Button
              size="sm"
              variant="outline"
              className="rounded-full"
              aria-label={t("characters.assistants.settingsTitle", { name: assistant.name })}
              onClick={() => open("/characters/$characterId/settings", assistant.id)}
            >
              <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} className="size-3.5" />
              {t("characters.assistants.settings")}
            </Button>
          </SettingsRow>
        ))
      )}
    </SettingsSection>
  );
}
