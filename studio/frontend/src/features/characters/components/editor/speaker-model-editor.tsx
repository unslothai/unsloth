// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { TaskModelPicker } from "@/features/scheduled-tasks/task-model-picker";
import { useT } from "@/i18n";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback } from "react";
import { speakerModelFromValue, speakerModelValue } from "../../speaker-model";
import type { CharacterModel } from "../../types";
import { EditorField } from "./editor-section";

export function SpeakerModelEditor({
  model,
  onChange,
  showHint = true,
}: {
  model: CharacterModel | null | undefined;
  onChange: (model: CharacterModel | null) => void;
  showHint?: boolean;
}) {
  const t = useT();
  const chatDefault = t("characters.speakerModel.chatDefault");
  const pick = useCallback((value: string | null) => onChange(speakerModelFromValue(value)), [onChange]);

  return (
    <EditorField label={t("characters.speakerModel.section")} hint={showHint ? t("characters.speakerModel.hint") : undefined} hideLabel={true}>
      <div className="speaker-model-picker flex min-w-0 max-w-md items-center gap-1 [&>button:first-child]:min-w-0" data-testid="speaker-model-picker">
        <TaskModelPicker value={speakerModelValue(model)} onChange={pick} placeholder={t("composerModelPicker.chip.selectModel")} align="start" />
        {model?.id ? (
          <Tooltip>
            <TooltipTrigger asChild={true}>
              <Button
                type="button"
                variant="ghost"
                size="icon-sm"
                aria-label={chatDefault}
                onClick={() => onChange(null)}
                className="shrink-0 text-muted-foreground"
              >
                <HugeiconsIcon icon={Cancel01Icon} strokeWidth={2} className="size-3.5" />
              </Button>
            </TooltipTrigger>
            <TooltipContent>{chatDefault}</TooltipContent>
          </Tooltip>
        ) : null}
      </div>
    </EditorField>
  );
}
