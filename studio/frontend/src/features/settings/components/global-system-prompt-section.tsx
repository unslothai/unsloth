// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import {
  refreshContextUsage,
  SystemPromptEditorDialog,
  type SystemPromptEditorValue,
  useGlobalSystemPromptStore,
} from "@/features/chat";
import { useT } from "@/i18n";
import { useId, useState } from "react";
import { SettingsSection } from "./settings-section";

export function GlobalSystemPromptSection() {
  const t = useT();
  const editorId = useId();
  const [editorOpen, setEditorOpen] = useState(false);
  // null while unedited, so a save from the dialog or another window shows here.
  const [draft, setDraft] = useState<string | null>(null);
  const systemPrompt = useGlobalSystemPromptStore(
    (state) => state.systemPrompt,
  );
  const systemVariables = useGlobalSystemPromptStore(
    (state) => state.systemVariables,
  );
  const setGlobalSystemPrompt = useGlobalSystemPromptStore(
    (state) => state.setGlobalSystemPrompt,
  );
  const text = draft ?? systemPrompt;

  const save = (value: SystemPromptEditorValue) => {
    setGlobalSystemPrompt(value);
    setDraft(null);
    void refreshContextUsage({ invalidate: true });
  };

  return (
    <SettingsSection
      title={t("settings.chat.globalSystemPrompt.label")}
      description={t("settings.chat.globalSystemPrompt.description")}
    >
      <div className="flex flex-col gap-2 pb-3">
        <label htmlFor={editorId} className="sr-only">
          {t("settings.chat.globalSystemPrompt.dialogTitle")}
        </label>
        <Textarea
          id={editorId}
          fieldSizing="fixed"
          rows={6}
          className="max-h-[calc(320px*var(--ui-space-scale,1))] resize-y font-mono text-xs md:text-xs"
          placeholder={t("settings.chat.globalSystemPrompt.placeholder")}
          value={text}
          onChange={(event) => setDraft(event.target.value)}
        />
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
          <span className="min-w-0 text-xs text-muted-foreground">
            {t("settings.chat.globalSystemPrompt.helperText")}
          </span>
          <div className="flex items-center gap-3">
            <Button variant="outline" onClick={() => setEditorOpen(true)}>
              {t("settings.chat.globalSystemPrompt.edit")}
            </Button>
            <Button
              variant="outline"
              disabled={draft === null || draft === systemPrompt}
              onClick={() => save({ systemPrompt: text, systemVariables })}
            >
              {t("common.save")}
            </Button>
          </div>
        </div>
      </div>
      <SystemPromptEditorDialog
        open={editorOpen}
        onOpenChange={setEditorOpen}
        systemPrompt={text}
        systemVariables={systemVariables}
        onSave={save}
        title={t("settings.chat.globalSystemPrompt.dialogTitle")}
        description={t("settings.chat.globalSystemPrompt.dialogDescription")}
        helperText={t("settings.chat.globalSystemPrompt.helperText")}
      />
    </SettingsSection>
  );
}
