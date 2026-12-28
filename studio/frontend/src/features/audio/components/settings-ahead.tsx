// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ComponentProps, useMemo, useState } from "react";

import {
  type AudioOptionValue,
  audioOptionSpecsFor,
  readAudioOptionValues,
  saveAudioOptionValues,
} from "../audio-options";
import { convertCaps, convertPitchSupport } from "../convert-policy";
import type { MusicGeneration } from "../hooks/use-music-generation";
import { useModelOptions } from "../records/model-options";
import { effectiveMusicMode } from "../music/music-policy";
import { parseMusicCapabilities } from "../music/music-types";
import {
  CloneOptions,
  ConvertOptions,
  MusicOptions,
  ToolOptions,
} from "../simple/options";
import { useAudioCloneStore } from "../stores/audio-clone-store";
import { useAudioConvertStore } from "../stores/audio-convert-store";
import { useAudioMusicStore } from "../stores/audio-music-store";
import { audioToolPanelsFor, isInstructionPanel } from "../tools/registry";
import {
  audioModelContextFor,
  claimedOptionNames,
  readsRequestInput,
  toolValueKey,
} from "../tools/select";
import type { AudioWorkflowId } from "../workflows";
import { RunSettings } from "./run-settings";

export function SettingsAhead({
  model,
  name,
  workflow,
  text,
  style,
  onStyle,
  described = false,
  music,
  rail,
}: {
  model: string;
  name: string;
  workflow: AudioWorkflowId;
  text: string;
  /** How it is said, which the box keeps whatever model is open. */
  style: string;
  onStyle: (style: string) => void;
  described?: boolean;
  music: MusicGeneration;
  rail: Omit<
    ComponentProps<typeof RunSettings>,
    "musicGeneration" | "samplingControls" | "audioOptionSpecs"
  >;
}) {
  const options = useModelOptions(model);
  const [values, setValues] = useState(() => readAudioOptionValues(model));
  const keep = (next: typeof values) => {
    setValues(next);
    saveAudioOptionValues(model, next);
  };
  const stored = useAudioCloneStore((state) => state.toolValues);
  const language = useAudioCloneStore((state) => state.language);
  const ctx = useMemo(
    () =>
      audioModelContextFor(options, {
        musicGeneration: workflow === "music",
        cudaMusicGeneration: false,
        musicNeedsDescription: false,
      }),
    [options, workflow],
  );
  const { specs, panelValues, bare } = useMemo(() => {
    const panels = audioToolPanelsFor(workflow, ctx);
    const claimed = claimedOptionNames(panels);
    const all = audioOptionSpecsFor(options, workflow);
    return {
      specs: all.filter((spec) => !claimed.has(spec.name)),
      bare: panels.length === 0 && all.length === 0,
      panelValues: Object.fromEntries(
        panels.map(({ id }) => [
          id,
          isInstructionPanel(id)
            ? { instructions: style }
            : stored[toolValueKey(model, workflow, id)],
        ]),
      ),
    };
  }, [options, workflow, ctx, stored, model, style]);
  return (
    <>
      {options && (
        <>
          <p className="py-4 text-pretty text-ui-13 leading-normal text-muted-foreground">
            {bare ? null : "Settings for "}
            <span translate="no" className="font-medium text-foreground">
              {name}
            </span>
            {bare
              ? " has no settings of its own."
              : ". What you set is there when it opens."}
          </p>
          {!described && <ToolOptions
            workflow={workflow}
            ctx={ctx}
            panelValues={panelValues}
            onPanel={(id, value) =>
              isInstructionPanel(id)
                ? onStyle((value as { instructions: string }).instructions)
                : useAudioCloneStore
                    .getState()
                    .setToolValue(toolValueKey(model, workflow, id), value)
            }
            specs={specs}
            core={{ text }}
          >
            {workflow === "convert" && <ConvertAhead ctx={ctx} />}
            {workflow === "clone" && (
              <CloneOptions
                clone={{ languageShown: readsRequestInput(ctx, "language"), language }}
              />
            )}
            {workflow === "music" && (
              <MusicAhead caps={options.audio_music} music={music} />
            )}
          </ToolOptions>}
        </>
      )}
      <RunSettings
        {...rail}
        status={options ?? null}
        ttsLoaded={rail.ttsLoaded}
        mossFrameLimit={null}
        musicGeneration={false}
        samplingControls={false}
        audioOptionSpecs={specs}
        audioOptionValues={values}
        handleAudioOptionChange={(option, value) => {
          const next = { ...values } as Record<string, AudioOptionValue>;
          if (value === undefined) delete next[option];
          else next[option] = value;
          keep(next);
        }}
        handleAudioOptionsReset={() => keep({})}
      />
    </>
  );
}

function ConvertAhead({ ctx }: { ctx: ReturnType<typeof audioModelContextFor> }) {
  const { mode: picked, pitch, pitchAuto } = useAudioConvertStore();
  const caps = convertCaps(ctx);
  const mode =
    caps && !caps.modes.includes(picked) ? (caps.modes[0] ?? "speech") : picked;
  return (
    <ConvertOptions
      convert={{
        caps,
        mode,
        pitch,
        pitchAuto,
        pitchSupport: convertPitchSupport(caps, mode, "source"),
      }}
    />
  );
}

function MusicAhead({ caps, music }: { caps: unknown; music: MusicGeneration }) {
  const mode = useAudioMusicStore((state) => state.mode);
  const parsed = parseMusicCapabilities(caps);
  return (
    <MusicOptions
      music={{ ...music, rule: parsed ? effectiveMusicMode(parsed, mode) : null }}
    />
  );
}
