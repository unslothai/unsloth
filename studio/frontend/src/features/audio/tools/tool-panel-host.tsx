// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ComposerChip } from "@/features/create";
import { AiSpeechIcon, SpeedMeterIcon } from "@/lib/hugeicons-derived";
import {
  AiMagicIcon,
  AiTranslateIcon,
  SmileIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { AudioOptionSpec } from "../audio-options";
import { ComposerChips } from "../components/composer-parts";
import type { AudioWorkflowId } from "../workflows";
import { audioToolPanelsFor } from "./registry";
import { panelValue } from "./select";
import type { AudioModelContext, CoreInputs } from "./types";

const PANEL_ICONS: Record<string, IconSvgElement> = {
  "speak-voice": AiSpeechIcon,
  "index-emotion": SmileIcon,
  "f5-speed-dialect": SpeedMeterIcon,
  "supertonic-language": AiTranslateIcon,
};

export function AudioToolPanels({
  workflow,
  ctx,
  values,
  onChange,
  specs,
  disabled,
  core,
}: {
  workflow: AudioWorkflowId;
  ctx: AudioModelContext;
  values: Readonly<Record<string, unknown>>;
  onChange: (panelId: string, value: unknown) => void;
  specs: AudioOptionSpec[];
  disabled: boolean;
  core?: CoreInputs;
}) {
  const panels = audioToolPanelsFor(workflow, ctx).map((panel) => {
    const value = panelValue(panel, values, specs);
    return {
      panel,
      value,
      form: (
        <panel.Component
          key={panel.id}
          value={value}
          onChange={(next: unknown) => onChange(panel.id, next)}
          specs={specs}
          disabled={disabled}
          ctx={ctx}
          core={core}
        />
      ),
    };
  });
  return (
    <>
      {panels.map(({ panel, form }) => (panel.inline ? form : null))}
      <ComposerChips>
        {panels.map(({ panel, value, form }) =>
          panel.inline ? null : (
            <ComposerChip
              key={panel.id}
              label={panel.title}
              icon={
                <HugeiconsIcon
                  icon={PANEL_ICONS[panel.id] ?? AiMagicIcon}
                  strokeWidth={1.75}
                  className="size-4"
                />
              }
              popover={form}
              attention={
                panel.validate?.(value, core ?? { text: "" }, ctx) != null
              }
            >
              {panel.summary?.(value, specs, ctx) ?? panel.title}
            </ComposerChip>
          ),
        )}
      </ComposerChips>
    </>
  );
}
