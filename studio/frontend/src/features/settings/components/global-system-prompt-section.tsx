// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  refreshContextUsage,
  SystemPromptEditorDialog,
  useGlobalSystemPromptStore,
} from "@/features/chat";
import { useT } from "@/i18n";
import { useState } from "react";
import { SettingsSection } from "./settings-section";

export function GlobalSystemPromptSection() {
  const t = useT();
  const [editorOpen, setEditorOpen] = useState(false);
  const systemPrompt = useGlobalSystemPromptStore(
    (state) => state.systemPrompt,
  );
  const systemVariables = useGlobalSystemPromptStore(
    (state) => state.systemVariables,
  );
  const setGlobalSystemPrompt = useGlobalSystemPromptStore(
    (state) => state.setGlobalSystemPrompt,
  );

  return (
    <SettingsSection
      title={t("settings.chat.globalSystemPrompt.label")}
      description={t("settings.chat.globalSystemPrompt.description")}
      action={
        <Button variant="outline" size="sm" onClick={() => setEditorOpen(true)}>
          {t("settings.chat.globalSystemPrompt.edit")}
        </Button>
      }
    >
      <SystemPromptEditorDialog
        open={editorOpen}
        onOpenChange={setEditorOpen}
        systemPrompt={systemPrompt}
        systemVariables={systemVariables}
        onSave={(value) => {
          setGlobalSystemPrompt(value);
          void refreshContextUsage({ invalidate: true });
        }}
        title={t("settings.chat.globalSystemPrompt.dialogTitle")}
        description={t("settings.chat.globalSystemPrompt.dialogDescription")}
        helperText={t("settings.chat.globalSystemPrompt.helperText")}
      />
    </SettingsSection>
  );
}
