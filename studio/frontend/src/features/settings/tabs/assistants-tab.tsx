// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Download01Icon, Upload01Icon } from "@hugeicons/core-free-icons";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { CARD_EXTENSIONS, exportCharacter, importCards } from "@/features/characters/actions";
import { listCharacters, updateCharacter } from "@/features/characters/api";
import {
  ASSISTANT_PREFERENCE_DEFAULTS,
  type NewAssistantDefaults,
  useAssistantPreferences,
} from "@/features/characters/assistant-preferences-store";
import {
  AssistantSettingsLayout,
  AssistantToolSettings,
  ThinkingPicker,
} from "@/features/characters/components/editor/assistant-defaults-editor";
import { useCharactersStore } from "@/features/characters/store";
import type { AssistantSettings, Character } from "@/features/characters/types";
import { type TranslationKey, useT } from "@/i18n";
import { Settings01Icon } from "@/lib/hugeicons-derived";
import { openFilePicker } from "@/lib/open-file-picker";
import { HugeiconsIcon } from "@hugeicons/react";
import { useNavigate } from "@tanstack/react-router";
import { useCallback, useEffect, useState } from "react";
import { SettingsResetButton } from "../components/settings-reset-button";
import { SettingsRow } from "../components/settings-row";
import { SettingsSection } from "../components/settings-section";
import { useSettingsDialogStore } from "../stores/settings-dialog-store";

const PLAIN_CHAT = "__plain__";

export function AssistantsTab() {
  const t = useT();
  const prefs = useAssistantPreferences();
  const [assistants, setAssistants] = useState<Character[] | null>(null);
  const refresh = useCallback(() => {
    listCharacters().then(
      (list) => setAssistants(list.filter((c) => Boolean(c.assistant))),
      () => setAssistants([]),
    );
  }, []);
  useEffect(refresh, [refresh]);

  const pristine =
    prefs.starters === ASSISTANT_PREFERENCE_DEFAULTS.starters &&
    prefs.modelHint === ASSISTANT_PREFERENCE_DEFAULTS.modelHint &&
    prefs.defaultAssistantId === ASSISTANT_PREFERENCE_DEFAULTS.defaultAssistantId &&
    Object.keys(prefs.newDefaults ?? {}).length === 0;
  const defaults: AssistantSettings = { ...prefs.newDefaults, emoji: "", starters: [] };
  const setDefaults = (next: AssistantSettings) => {
    const { webSearch, webFetch, deepResearch, codeTools, mcpTools, thinking, thinkingEffort } = next;
    const kept: NewAssistantDefaults = { webSearch, webFetch, deepResearch, codeTools, mcpTools, thinking, thinkingEffort };
    for (const key of Object.keys(kept) as (keyof NewAssistantDefaults)[]) {
      if (kept[key] === undefined) delete kept[key];
    }
    prefs.set({ newDefaults: kept });
  };
  const editor = { assistant: defaults, onChange: setDefaults };
  // A deleted default reads as a plain chat, which is what New chat falls back to.
  const defaultId =
    prefs.defaultAssistantId && assistants?.some((a) => a.id === prefs.defaultAssistantId)
      ? prefs.defaultAssistantId
      : PLAIN_CHAT;

  const toggle = (key: "starters" | "modelHint", label: TranslationKey, description: TranslationKey) => (
    <SettingsRow label={t(label)} description={t(description)}>
      <Switch aria-label={t(label)} checked={prefs[key]} onCheckedChange={(checked) => prefs.set({ [key]: checked })} />
    </SettingsRow>
  );

  // A card without the assistant extension imports as a character; from here it is meant as an assistant.
  const importAssistants = () =>
    openFilePicker(`${CARD_EXTENSIONS},image/png,application/json`, (files) => {
      void importCards(files, t).then(async (imported) => {
        for (const character of imported) {
          if (character.assistant) continue;
          const updated = await updateCharacter(character.id, { assistant: { emoji: "", starters: [] } }).catch(() => null);
          if (updated) useCharactersStore.getState().upsert(updated);
        }
        refresh();
      });
    });

  return (
    <div className="settings-page">
      <header className="flex items-start justify-between gap-4">
        <h1 className="min-w-0 text-xl font-semibold font-heading">{t("settings.tabs.assistants")}</h1>
        <SettingsResetButton pristine={pristine} label={t("settings.assistants.reset")} onReset={prefs.reset} />
      </header>

      <SettingsSection title={t("settings.assistants.newChatSection")}>
        <SettingsRow
          label={t("settings.assistants.defaultAssistant")}
          description={t("settings.assistants.defaultAssistantDescription")}
        >
          <Select
            value={defaultId}
            onValueChange={(value) => prefs.set({ defaultAssistantId: value === PLAIN_CHAT ? null : value })}
          >
            <SelectTrigger size="sm" className="w-48" aria-label={t("settings.assistants.defaultAssistant")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              <SelectItem value={PLAIN_CHAT}>{t("settings.assistants.plainChat")}</SelectItem>
              {(assistants ?? []).map((assistant) => (
                <SelectItem key={assistant.id} value={assistant.id}>
                  {assistant.assistant?.emoji ? `${assistant.assistant.emoji} ` : ""}
                  {assistant.name}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </SettingsRow>
      </SettingsSection>

      <SettingsSection title={t("settings.assistants.chatSection")}>
        {toggle("starters", "settings.assistants.starters", "settings.assistants.startersDescription")}
        {toggle("modelHint", "settings.assistants.modelHint", "settings.assistants.modelHintDescription")}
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

      <YourAssistants assistants={assistants} onImport={importAssistants} />
    </div>
  );
}

function YourAssistants({ assistants, onImport }: { assistants: Character[] | null; onImport: () => void }) {
  const t = useT();
  const navigate = useNavigate();
  const open = (characterId?: string) => {
    useSettingsDialogStore.getState().closeDialog();
    void (characterId
      ? navigate({ to: "/characters/$characterId/settings", params: { characterId } })
      : navigate({ to: "/assistants" }));
  };
  return (
    <SettingsSection
      title={t("settings.assistants.yoursSection")}
      description={t("settings.assistants.yoursSectionDescription")}
      action={
        <Button size="sm" variant="outline" className="rounded-full" onClick={onImport}>
          <HugeiconsIcon icon={Upload01Icon} strokeWidth={1.75} className="size-3.5" />
          {t("settings.assistants.import")}
        </Button>
      }
    >
      {assistants === null ? null : assistants.length === 0 ? (
        <SettingsRow label={t("settings.assistants.none")} description={t("settings.assistants.noneDescription")}>
          <Button size="sm" variant="outline" className="rounded-full" onClick={() => open()}>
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
            <div className="flex items-center gap-2">
              <Button
                size="icon"
                variant="ghost"
                className="size-8 rounded-full"
                aria-label={t("settings.assistants.exportOne", { name: assistant.name })}
                title={t("settings.assistants.export")}
                onClick={() => void exportCharacter(assistant, "json", t)}
              >
                <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} className="size-4" />
              </Button>
              <Button
                size="sm"
                variant="outline"
                className="rounded-full"
                aria-label={t("characters.assistants.settingsTitle", { name: assistant.name })}
                onClick={() => open(assistant.id)}
              >
                <HugeiconsIcon icon={Settings01Icon} strokeWidth={1.75} className="size-3.5" />
                {t("characters.assistants.settings")}
              </Button>
            </div>
          </SettingsRow>
        ))
      )}
    </SettingsSection>
  );
}
