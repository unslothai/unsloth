// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { InferenceStatusResponse } from "@/features/chat";
import { useId, useState } from "react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { ParamSlider } from "@/features/chat";
import {
  AdvancedSettings,
  PanelField,
  PanelGroup,
  PanelSelect,
} from "@/features/create";
import { PillTabs } from "@/features/model-picker/components/model-selector/pill-tabs";
import { toast } from "@/lib/toast";
import type { ConnectionVoice } from "../api";
import { splitAudioOptions } from "../audio-options";
import { AudioOptionFields } from "../audio-options-fields";
import {
  MINIMAX_MUSIC_DEFAULT_SECONDS,
  MINIMAX_MUSIC_FRAMES_PER_SECOND,
  MOSS_TTS_DEFAULT_SECONDS,
  MOSS_TTS_FRAMES_PER_SECOND,
} from "../audio-page-policy";
import { TTS_MAX_TOKENS } from "../audio-workspace-constants";
import type { AudioHostState } from "../hooks/audio-host-state";
import type { AudioModelSlot } from "../hooks/use-audio-model-slot";
import { useConnectionVoices } from "../hooks/use-connection-voices";
import type { SpeakConnection } from "../hooks/use-speak-connection";
import type { SpeechGeneration } from "../hooks/use-speech-generation";
import { DEFAULT_VOICE, firstVoice } from "../speak-connection-models";
import { Field } from "./field";

export function RunSettings({
  musicGeneration,
  audioDevice,
  busy,
  modelBusy,
  status,
  setAudioDeviceState,
  ttsLoaded,
  handleEject,
  samplingControls,
  audioOptionSpecs,
  temperature,
  mossFrameLimit,
  handleTemperatureChange,
  musicSeconds,
  musicRange,
  setMinimaxMaxSeconds,
  cudaMusicGeneration,
  mossMaxSeconds,
  mossMaxSecondsLimit,
  setMossMaxSeconds,
  maxTokens,
  setMaxTokens,
  audioOptionValues,
  handleAudioOptionChange,
  handleAudioOptionsReset,
}: Pick<
  SpeechGeneration,
  | "samplingControls"
  | "audioOptionSpecs"
  | "temperature"
  | "mossFrameLimit"
  | "handleTemperatureChange"
  | "musicSeconds"
  | "musicRange"
  | "setMinimaxMaxSeconds"
  | "cudaMusicGeneration"
  | "mossMaxSeconds"
  | "mossMaxSecondsLimit"
  | "setMossMaxSeconds"
  | "maxTokens"
  | "setMaxTokens"
  | "audioOptionValues"
  | "handleAudioOptionChange"
  | "handleAudioOptionsReset"
  | "ttsLoaded"
> &
  Pick<AudioHostState, "audioDevice" | "busy"> &
  Pick<AudioModelSlot, "handleEject"> & {
    /** The model is at work for any tool, so it cannot be moved. */
    modelBusy: boolean;
    status: Partial<InferenceStatusResponse> | null;
    musicGeneration: boolean;
    setAudioDeviceState: (next: string) => void;
  }) {
  const { everyday, advanced } = splitAudioOptions(audioOptionSpecs);
  const optionFields = {
    values: audioOptionValues,
    onChange: handleAudioOptionChange,
    disabled: busy === "generating",
    family: status?.audio_family,
  };
  return (
    <>
      <PanelGroup
        title="Sound"
        action={
          Object.keys(audioOptionValues).length > 0 && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="-mr-2 h-6 rounded-full px-2 text-ui-12 text-muted-foreground"
              onClick={handleAudioOptionsReset}
            >
              Reset
            </Button>
          )
        }
      >
        {!musicGeneration && samplingControls ? (
          <ParamSlider
            label="Temperature"
            value={temperature}
            min={0}
            max={mossFrameLimit !== null ? 2 : 1.5}
            step={0.05}
            onChange={handleTemperatureChange}
          />
        ) : null}
        {musicGeneration ? (
          <ParamSlider
            label="Max duration (seconds)"
            value={musicSeconds}
            min={musicRange.min}
            max={musicRange.max}
            step={1 / MINIMAX_MUSIC_FRAMES_PER_SECOND}
            onChange={setMinimaxMaxSeconds}
            valueSize={8}
            info={
              cudaMusicGeneration
                ? `Starts at ${MINIMAX_MUSIC_DEFAULT_SECONDS} seconds. MiniMax Music 3 generates ${MINIMAX_MUSIC_FRAMES_PER_SECOND} frames per second, up to ${musicRange.max} seconds.`
                : `Starts at ${MINIMAX_MUSIC_DEFAULT_SECONDS} seconds. This model generates between ${musicRange.min} and ${musicRange.max} seconds.`
            }
          />
        ) : mossFrameLimit !== null ? (
          <ParamSlider
            label="Max duration (seconds)"
            value={mossMaxSeconds}
            min={1}
            max={mossMaxSecondsLimit}
            step={1 / MOSS_TTS_FRAMES_PER_SECOND}
            onChange={setMossMaxSeconds}
            valueSize={8}
            info={`Starts at ${MOSS_TTS_DEFAULT_SECONDS} seconds. This model reports ${mossFrameLimit?.toLocaleString()} frames (${mossMaxSecondsLimit.toLocaleString(undefined, { maximumFractionDigits: 2 })} seconds); the prompt uses part of that context.`}
          />
        ) : samplingControls ? (
          <ParamSlider
            label="Max tokens"
            value={maxTokens}
            min={256}
            max={TTS_MAX_TOKENS}
            step={256}
            onChange={setMaxTokens}
          />
        ) : null}
        {everyday.length > 0 ? (
          <AudioOptionFields specs={everyday} {...optionFields} />
        ) : null}
      </PanelGroup>
      <PanelGroup title="Load model into">
          <PillTabs
            ariaLabel="Load model into"
            value={audioDevice === "cpu" ? "cpu" : "auto"}
            disabled={modelBusy}
            onValueChange={(value) => {
              const next = value === "cpu" ? "cpu" : "auto";
              if (next === audioDevice) return;
              // MiniMax needs CUDA; the backend refusal cannot save an already-ejected model.
              if (next === "cpu" && status?.audio_type === "minimax_music3") {
                toast.info(
                  "MiniMax Music 3 needs a GPU, so it cannot be held in CPU RAM.",
                );
                return;
              }
              setAudioDeviceState(next);
              if (ttsLoaded) handleEject();
            }}
            className="w-full"
            tabs={[
              { value: "auto", label: "Automatic" },
              { value: "cpu", label: "CPU RAM" },
            ]}
          />
          <p className="text-ui-12 leading-normal text-muted-foreground">
            {audioDevice === "cpu"
              ? "New loads go into system RAM instead of the GPU. Slower to generate, and no GPU memory is used."
              : "New loads use the GPU when there is one, and the CPU otherwise."}
          </p>
      </PanelGroup>
      {advanced.length > 0 && (
        <AdvancedSettings
          label="More"
          changed={advanced.some(({ name }) => audioOptionValues[name] !== undefined)}
        >
          <div className="grid min-w-0 grid-cols-1 gap-4 [&_.panel-number-input]:-mr-3">
            <AudioOptionFields specs={advanced} {...optionFields} />
          </div>
        </AdvancedSettings>
      )}
    </>
  );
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

export function ConnectionVoiceFields({
  connection,
  setVoice,
  setSpeed,
}: {
  connection: SpeakConnection;
  setVoice: (value: string) => void;
  setSpeed: (value: number) => void;
}) {
  const voices = useConnectionVoices(connection.providerId, connection.model);
  return (
    <div className="grid w-72 max-w-full gap-4">
      <VoiceField connection={connection} voices={voices} setVoice={setVoice} />
      <ParamSlider
        label="Speed"
        value={connection.speed}
        min={0.25}
        max={connection.maxSpeed}
        step={0.05}
        onChange={setSpeed}
      />
      <p className="text-ui-13 text-muted-foreground">
        {connection.providerName} speaks this. Your text goes there, and it may
        charge for each clip.
      </p>
    </div>
  );
}

export function ConnectionRunSettings({
  connection,
  style,
  setStyle,
  setVoice,
  setSpeed,
}: {
  connection: SpeakConnection;
  style: string;
  setStyle: (value: string) => void;
  setVoice: (value: string) => void;
  setSpeed: (value: number) => void;
}) {
  const voices = useConnectionVoices(connection.providerId, connection.model);
  return (
    <>
      <PanelGroup title="Voice">
        <VoiceField connection={connection} voices={voices} setVoice={setVoice} />
        <ParamSlider
          label="Speed"
          value={connection.speed}
          min={0.25}
          max={connection.maxSpeed}
          step={0.05}
          onChange={setSpeed}
        />
        <PanelField label="Style" hint="How it is said. Models that take no such words leave them out.">
          <Textarea
            aria-label="Style"
            rows={2}
            value={style}
            onChange={(event) => setStyle(event.target.value)}
            placeholder="Calm and warm, a little slow"
          />
        </PanelField>
      </PanelGroup>
      <PanelGroup title="Runs on">
        <p className="text-ui-12 leading-normal text-muted-foreground">
          {connection.providerName}. Your text goes there, and it may charge for
          each clip.
        </p>
      </PanelGroup>
    </>
  );
}
