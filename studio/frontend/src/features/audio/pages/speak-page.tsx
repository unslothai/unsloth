// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { ParamSlider } from "@/features/chat";
import {
  COMPOSER_INPUT,
  ComposerChip,
  ComposerPrompt,
} from "@/features/create";
import { AiSpeechIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { DashboardSpeed01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ComponentProps } from "react";
import { SPEECH_TEXT_EXAMPLES } from "../audio-workspace-constants";
import {
  COMPOSER_FIELD_INPUT,
  ComposerChips,
  ComposerField,
} from "../components/composer-parts";
import { Field } from "../components/field";
import { useNextExample } from "../components/prompt-examples";
import type { SpeakConnection } from "../hooks/use-speak-connection";
import { TtsRailFields } from "./tts-workspace";

export function SpeakRail(
  props: Omit<ComponentProps<typeof TtsRailFields>, "musicGeneration">,
) {
  return <TtsRailFields {...props} musicGeneration={false} />;
}

export function SpeakConnectionRail({
  connection,
  prompt,
  setPrompt,
  instructions,
  setInstructions,
  setVoice,
  setSpeed,
  disabled,
}: {
  connection: SpeakConnection;
  prompt: string;
  setPrompt: (value: string) => void;
  instructions: string;
  setInstructions: (value: string) => void;
  setVoice: (value: string) => void;
  setSpeed: (value: number) => void;
  disabled: boolean;
}) {
  const nextExample = useNextExample(SPEECH_TEXT_EXAMPLES);
  return (
    <>
      <ComposerPrompt
        onExample={prompt.trim() ? undefined : () => setPrompt(nextExample())}
        onClear={prompt ? () => setPrompt("") : undefined}
      >
        <Textarea
          data-type-to-activate="prompt"
          id="audio-prompt"
          aria-label="Text"
          rows={2}
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
          placeholder={`Type what ${connection.providerName} should say`}
          className={cn(COMPOSER_INPUT, "min-h-18")}
        />
      </ComposerPrompt>
      <ComposerField
        htmlFor="audio-instructions"
        label="Style"
        tag="Optional"
        hint="Sent to models that take instructions; others ignore them."
      >
        <Textarea
          id="audio-instructions"
          rows={1}
          value={instructions}
          onChange={(event) => setInstructions(event.target.value)}
          placeholder="Warm, measured delivery with a calm, conversational tone"
          className={COMPOSER_FIELD_INPUT}
        />
      </ComposerField>
      <ComposerChips>
        <ComposerChip
          label="Voice"
          icon={
            <HugeiconsIcon
              icon={AiSpeechIcon}
              strokeWidth={1.75}
              className="size-4"
            />
          }
          popover={
            <Field
              label="Voice"
              htmlFor="audio-connection-voice"
              hint="A voice the provider offers. Empty uses alloy."
            >
              <Input
                id="audio-connection-voice"
                value={connection.voice}
                onChange={(event) => setVoice(event.target.value)}
                placeholder="alloy"
              />
            </Field>
          }
        >
          {connection.voice || "alloy"}
        </ComposerChip>
        <ComposerChip
          label="Speed"
          icon={
            <HugeiconsIcon
              icon={DashboardSpeed01Icon}
              strokeWidth={1.75}
              className="size-4"
            />
          }
          popover={
            <ParamSlider
              label="Speed"
              value={connection.speed}
              min={0.25}
              max={connection.maxSpeed}
              step={0.05}
              onChange={setSpeed}
              disabled={disabled}
            />
          }
        >
          {`${Number(connection.speed.toFixed(2))}×`}
        </ComposerChip>
      </ComposerChips>
    </>
  );
}
