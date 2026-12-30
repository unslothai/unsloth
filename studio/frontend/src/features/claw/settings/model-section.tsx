// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/agent";
import "@/i18n/en/surfaces";
import type { ReactElement } from "react";
import { Button } from "@/components/ui/button";
import { EffortSelect, useTakesEffort } from "@/features/scheduled-tasks/effort-row";
import { useT } from "@/i18n";
import { showAgentRunSettings } from "../chat/panel-room";
import { ClawModelRow, useAgentModelPick } from "../pickers";
import { useClawStore } from "../store";
import type { ClawSettings, DeepPartial } from "../types";
import { SELECT_TRIGGER, SettingsRow, SettingsSection } from "./settings-ui";

export function ModelSection({
  settings,
  save,
  name,
}: {
  settings: ClawSettings;
  save: (patch: DeepPartial<ClawSettings>) => Promise<boolean>;
  name: string;
}): ReactElement {
  const t = useT();
  const gone = useClawStore((state) => Boolean(state.status?.model.problem) && state.status?.model.id === settings.model);
  const takesEffort = useTakesEffort(settings.model);
  const pick = useAgentModelPick(settings.model, save);
  return (
    <SettingsSection title={t("claw.settings.model.label")} anchor="model">
      <ClawModelRow name={name} value={settings.model} onChange={pick} gone={gone} />
      {takesEffort && (
        <SettingsRow label={t("scheduledTasks.form.reasoning")} field={true}>
          <EffortSelect
            model={settings.model}
            value={settings.reasoning_effort}
            onChange={(effort) => void save({ reasoning_effort: effort })}
            className={SELECT_TRIGGER}
          />
        </SettingsRow>
      )}
      <SettingsRow label={t("runSettings.title")}>
        <Button type="button" variant="outline" size="sm" onClick={showAgentRunSettings} data-claw-run-settings="">
          {t("settings.general.rag.openSettings")}
        </Button>
      </SettingsRow>
    </SettingsSection>
  );
}
