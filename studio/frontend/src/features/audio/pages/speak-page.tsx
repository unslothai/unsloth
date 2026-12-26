// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { ParamSlider } from "@/features/chat";
import {
  COMPOSER_INPUT,
  ComposerChip,
  ComposerPrompt,
  PanelGroup,
  PanelSelect,
} from "@/features/create";
import { AiSpeechIcon, SpeedMeterIcon } from "@/lib/hugeicons-derived";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ComponentProps, useEffect, useId, useState } from "react";
import type { ConnectionVoice } from "../api";
import {
  COMPOSER_FIELD_INPUT,
  ComposerChips,
  ComposerField,
} from "../components/composer-parts";
import { Field } from "../components/field";
import { RailAdvanced } from "../components/rail-advanced";
import { useConnectionVoices } from "../hooks/use-connection-voices";
import type { SpeakConnection } from "../hooks/use-speak-connection";
import { DEFAULT_VOICE, firstVoice } from "../speak-connection-models";
import { TtsRailFields } from "./tts-workspace";

export function SpeakRail(
  props: Omit<ComponentProps<typeof TtsRailFields>, "musicGeneration">,
) {
  return <TtsRailFields {...props} musicGeneration={false} />;
}

const OTHER = "\u0000other";

function VoiceField({
  connection,
  voices,
  setVoice,
}: {
  connection: SpeakConnection;
  voices: readonly ConnectionVoice[];
  setVoice: (value: string) => void;
}) {
  const id = useId();
  const [typing, setTyping] = useState(false);
  const known = (voice: string) => voices.some((option) => option.id === voice);
  if (voices.length > 0 && !typing && (!connection.voice || known(connection.voice)))
    return (
      <PanelSelect
        label="Voice"
        value={connection.voice || firstVoice(voices)}
        options={[
          ...voices.map(
            (voice) =>
              [voice.id, voice.name.charAt(0).toUpperCase() + voice.name.slice(1)] as const,
          ),
          [OTHER, "Another voice…"],
        ]}
        onChange={(voice) => (voice === OTHER ? setTyping(true) : setVoice(voice))}
      />
    );
  return (
    <Field
      label="Voice"
      htmlFor={id}
      hint="A voice the provider offers. Empty uses alloy."
    >
      <Input
        id={id}
        value={connection.voice}
        autoFocus={typing}
        onBlur={() => setTyping(false)}
        onChange={(event) => setVoice(event.target.value)}
        placeholder={DEFAULT_VOICE}
      />
    </Field>
  );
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
  const voices = useConnectionVoices(connection.providerId, connection.model);
  const { voice } = connection;
  useEffect(() => {
    if (!voice && voices.length > 0) setVoice(firstVoice(voices));
    // eslint-disable-next-line react-hooks/exhaustive-deps -- setVoice only stores the value
  }, [voice, voices]);
  const speed = (
    <ParamSlider
      label="Speed"
      value={connection.speed}
      min={0.25}
      max={connection.maxSpeed}
      step={0.05}
      onChange={setSpeed}
      disabled={disabled}
    />
  );
  return (
    <>
      <RailAdvanced>
        <PanelGroup title="Voice">
          <VoiceField
            connection={connection}
            voices={voices}
            setVoice={setVoice}
          />
          {speed}
        </PanelGroup>
        <PanelGroup title="Runs on">
          <p className="text-ui-12 leading-normal text-muted-foreground">
            {connection.providerName}. Your text goes there, and it may bill
            your account for each clip.
          </p>
        </PanelGroup>
      </RailAdvanced>
      <ComposerPrompt save={{ text: prompt, kind: "audio" }}>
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
            <VoiceField
              connection={connection}
              voices={voices}
              setVoice={setVoice}
            />
          }
        >
          {connection.voice || firstVoice(voices)}
        </ComposerChip>
        <ComposerChip
          label="Speed"
          icon={
            <HugeiconsIcon
              icon={SpeedMeterIcon}
              strokeWidth={1.75}
              className="size-4"
            />
          }
          popover={speed}
        >
          {`${Number(connection.speed.toFixed(2))}×`}
        </ComposerChip>
      </ComposerChips>
    </>
  );
}
