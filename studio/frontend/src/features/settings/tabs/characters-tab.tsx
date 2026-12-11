// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import {
  type SortKey,
  readSort,
  writeSort,
} from "@/features/characters/library-filters";
import {
  type CardShape,
  useCharacterPreferences,
} from "@/features/characters/preferences-store";
import { useT } from "@/i18n";
import { useState } from "react";
import { SettingsRow } from "../components/settings-row";
import { SettingsSection } from "../components/settings-section";

export function CharactersTab() {
  const t = useT();
  const prefs = useCharacterPreferences();
  // The page keeps the last sort it was shown with; this sets the same stored choice.
  const [sort, setSort] = useState<SortKey>(readSort);
  return (
    <div className="settings-page">
      <header className="flex flex-col gap-1">
        <h1 className="text-xl font-semibold font-heading">
          {t("settings.tabs.characters")}
        </h1>
      </header>

      <SettingsSection title={t("settings.characters.librarySection")}>
        <SettingsRow
          label={t("settings.characters.cardShape")}
          description={t("settings.characters.cardShapeDescription")}
        >
          <Select
            value={prefs.cardShape}
            onValueChange={(value) =>
              prefs.set({ cardShape: value as CardShape })
            }
          >
            <SelectTrigger
              size="sm"
              className="w-48"
              aria-label={t("settings.characters.cardShape")}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              <SelectItem value="portrait">
                {t("settings.characters.cardShapePortrait")}
              </SelectItem>
              <SelectItem value="square">
                {t("settings.characters.cardShapeSquare")}
              </SelectItem>
            </SelectContent>
          </Select>
        </SettingsRow>
        <SettingsRow
          label={t("settings.characters.sort")}
          description={t("settings.characters.sortDescription")}
        >
          <Select
            value={sort}
            onValueChange={(value) => {
              setSort(value as SortKey);
              writeSort(value as SortKey);
            }}
          >
            <SelectTrigger
              size="sm"
              className="w-48"
              aria-label={t("settings.characters.sort")}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              <SelectItem value="recent">
                {t("characters.sort.recent")}
              </SelectItem>
              <SelectItem value="name">{t("characters.sort.name")}</SelectItem>
              <SelectItem value="newest">
                {t("characters.sort.newest")}
              </SelectItem>
            </SelectContent>
          </Select>
        </SettingsRow>
      </SettingsSection>

      <SettingsSection title={t("settings.characters.chatSection")}>
        <SettingsRow
          label={t("settings.characters.chatPortraits")}
          description={t("settings.characters.chatPortraitsDescription")}
        >
          <Switch
            aria-label={t("settings.characters.chatPortraits")}
            checked={prefs.chatPortraits}
            onCheckedChange={(chatPortraits) => prefs.set({ chatPortraits })}
          />
        </SettingsRow>
        <SettingsRow
          label={t("settings.characters.replySuggestions")}
          description={t("settings.characters.replySuggestionsDescription")}
        >
          <Switch
            aria-label={t("settings.characters.replySuggestions")}
            checked={prefs.replySuggestions}
            onCheckedChange={(replySuggestions) =>
              prefs.set({ replySuggestions })
            }
          />
        </SettingsRow>
      </SettingsSection>
    </div>
  );
}
