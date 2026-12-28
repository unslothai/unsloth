// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { ClampedNumberInput } from "@/features/characters/components/clamped-number-input";
import { readSort, type SortKey, writeSort } from "@/features/characters/library-filters";
import {
  CHARACTER_PREFERENCE_DEFAULTS,
  type CharacterPreferenceValues,
  LORE_BUDGET_RANGE,
  LORE_SCAN_DEPTH_RANGE,
  useCharacterPreferences,
} from "@/features/characters/preferences-store";
import { type TranslationKey, useT } from "@/i18n";
import { useState } from "react";
import { SettingsResetButton } from "../components/settings-reset-button";
import { SettingsRow } from "../components/settings-row";
import { SettingsSection } from "../components/settings-section";

type ChoiceKey = "cardShape" | "chatAvatars" | "exampleDialogue" | "replyOrder" | "narration";
type ToggleKey = "timestamps" | "replySuggestions" | "trimIncomplete" | "collapseBlankLines" | "allowSelfReplies" | "autoNarrate";

const CHOICES: Record<ChoiceKey, [string, TranslationKey][]> = {
  cardShape: [
    ["portrait", "settings.characters.cardShapePortrait"],
    ["square", "settings.characters.cardShapeSquare"],
  ],
  chatAvatars: [
    ["portrait", "settings.characters.avatarPortrait"],
    ["square", "settings.characters.avatarSquare"],
    ["circle", "settings.characters.avatarCircle"],
    ["hidden", "settings.characters.avatarHidden"],
  ],
  exampleDialogue: [
    ["always", "settings.characters.examplesAlways"],
    ["never", "settings.characters.examplesNever"],
  ],
  narration: [
    ["all", "settings.characters.narrationAll"],
    ["skipActions", "settings.characters.narrationSkipActions"],
    ["dialogue", "settings.characters.narrationDialogue"],
  ],
  replyOrder: [
    ["natural", "characters.panel.orderNatural"],
    ["list", "characters.panel.orderList"],
    ["manual", "characters.panel.orderManual"],
  ],
};

export function CharactersTab() {
  const t = useT();
  const prefs = useCharacterPreferences();
  const pristine = (
    Object.keys(CHARACTER_PREFERENCE_DEFAULTS) as (keyof typeof CHARACTER_PREFERENCE_DEFAULTS)[]
  ).every((key) => prefs[key] === CHARACTER_PREFERENCE_DEFAULTS[key]);
  const [sort, setSort] = useState<SortKey>(readSort);

  const choice = (key: ChoiceKey, label: TranslationKey, description: TranslationKey) => (
    <SettingsRow label={t(label)} description={t(description)}>
      <Select
        value={prefs[key]}
        onValueChange={(value) => prefs.set({ [key]: value } as Partial<CharacterPreferenceValues>)}
      >
        <SelectTrigger size="sm" className="w-48" aria-label={t(label)}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent align="end">
          {CHOICES[key].map(([value, text]) => (
            <SelectItem key={value} value={value}>
              {t(text)}
            </SelectItem>
          ))}
        </SelectContent>
      </Select>
    </SettingsRow>
  );

  const toggle = (key: ToggleKey, label: TranslationKey, description: TranslationKey) => (
    <SettingsRow label={t(label)} description={t(description)}>
      <Switch aria-label={t(label)} checked={prefs[key]} onCheckedChange={(checked) => prefs.set({ [key]: checked })} />
    </SettingsRow>
  );

  const number = (
    key: "loreScanDepth" | "loreBudget",
    range: { min: number; max: number },
    label: TranslationKey,
    description: TranslationKey,
    unit: TranslationKey,
  ) => (
    <SettingsRow label={t(label)} description={t(description)}>
      <div className="flex items-center gap-1.5">
        <ClampedNumberInput
          min={range.min}
          max={range.max}
          value={prefs[key]}
          commitOnBlur={true}
          className="h-control w-24"
          aria-label={t(label)}
          onChange={(value) => prefs.set({ [key]: value })}
        />
        <span className="w-16 text-xs font-medium text-muted-foreground">{t(unit)}</span>
      </div>
    </SettingsRow>
  );

  return (
    <div className="settings-page">
      <header className="flex items-start justify-between gap-4">
        <h1 className="min-w-0 text-xl font-semibold font-heading">{t("settings.tabs.characters")}</h1>
        <SettingsResetButton
          pristine={pristine}
          label={t("settings.characters.reset")}
          onReset={prefs.reset}
        />
      </header>

      <SettingsSection title={t("settings.characters.librarySection")}>
        {choice("cardShape", "settings.characters.cardShape", "settings.characters.cardShapeDescription")}
        <SettingsRow label={t("settings.characters.sort")} description={t("settings.characters.sortDescription")}>
          <Select
            value={sort}
            onValueChange={(value) => {
              setSort(value as SortKey);
              writeSort(value as SortKey);
            }}
          >
            <SelectTrigger size="sm" className="w-48" aria-label={t("settings.characters.sort")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              <SelectItem value="recent">{t("characters.sort.recent")}</SelectItem>
              <SelectItem value="name">{t("characters.sort.name")}</SelectItem>
              <SelectItem value="newest">{t("characters.sort.newest")}</SelectItem>
            </SelectContent>
          </Select>
        </SettingsRow>
      </SettingsSection>

      <SettingsSection title={t("settings.characters.chatSection")}>
        {choice("chatAvatars", "settings.characters.avatars", "settings.characters.avatarsDescription")}
        {toggle("timestamps", "settings.characters.timestamps", "settings.characters.timestampsDescription")}
        {toggle("replySuggestions", "settings.characters.replySuggestions", "settings.characters.replySuggestionsDescription")}
      </SettingsSection>

      <SettingsSection title={t("settings.characters.repliesSection")}>
        {toggle("trimIncomplete", "settings.characters.trimIncomplete", "settings.characters.trimIncompleteDescription")}
        {toggle("collapseBlankLines", "settings.characters.collapseBlankLines", "settings.characters.collapseBlankLinesDescription")}
        {choice("exampleDialogue", "settings.characters.examples", "settings.characters.examplesDescription")}
      </SettingsSection>

      <SettingsSection title={t("settings.characters.voiceSection")}>
        {toggle("autoNarrate", "settings.characters.autoNarrate", "settings.characters.autoNarrateDescription")}
        {choice("narration", "settings.characters.narration", "settings.characters.narrationDescription")}
      </SettingsSection>

      <SettingsSection title={t("settings.characters.loreSection")}>
        {number("loreScanDepth", LORE_SCAN_DEPTH_RANGE, "settings.characters.loreScanDepth", "settings.characters.loreScanDepthDescription", "settings.characters.loreScanDepthUnit")}
        {number("loreBudget", LORE_BUDGET_RANGE, "settings.characters.loreBudget", "settings.characters.loreBudgetDescription", "settings.characters.loreBudgetUnit")}
      </SettingsSection>

      <SettingsSection title={t("settings.characters.groupSection")}>
        {choice("replyOrder", "settings.characters.replyOrder", "settings.characters.replyOrderDescription")}
        {toggle("allowSelfReplies", "settings.characters.selfReplies", "settings.characters.selfRepliesDescription")}
      </SettingsSection>
    </div>
  );
}
