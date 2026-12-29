// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { ReactNode } from "react";

import {
  PanelCount,
  PanelGroup,
  PanelSelect,
  PanelSlider,
  PanelSwitch,
} from "@/features/create";
import type { AudioOptionSpec } from "../audio-options";
import { AUTO_LANGUAGE, languageNames } from "../components/language-select";
import type { CloneGeneration } from "../hooks/use-clone-generation";
import type { ConvertGeneration } from "../hooks/use-convert-generation";
import type { MusicGeneration } from "../hooks/use-music-generation";
import { variationsFor, variationsMax } from "../music/music-policy";
import { useAudioCloneStore } from "../stores/audio-clone-store";
import { useAudioConvertStore } from "../stores/audio-convert-store";
import { useAudioMusicStore } from "../stores/audio-music-store";
import { audioToolPanelsFor } from "../tools/registry";
import { panelValue } from "../tools/select";
import type { AudioModelContext, CoreInputs } from "../tools/types";
import type { AudioWorkflowId } from "../workflows";

const VOICE = "speak-voice";

export function ToolOptions({
  workflow,
  ctx,
  panelValues,
  onPanel,
  specs,
  core,
  children,
}: {
  workflow: AudioWorkflowId;
  ctx: AudioModelContext;
  panelValues: Readonly<Record<string, unknown>>;
  onPanel: (id: string, value: unknown) => void;
  specs: readonly AudioOptionSpec[];
  core: CoreInputs;
  children?: ReactNode;
}) {
  const panels = audioToolPanelsFor(workflow, ctx).filter(({ id }) => id !== VOICE);
  return (
    <PanelGroup>
      {children}
      {panels.map((panel) => (
        <section key={panel.id} aria-label={panel.title} className="grid gap-4 empty:hidden">
          <panel.Component
            value={panelValue(panel, panelValues, [...specs])}
            onChange={(next: unknown) => onPanel(panel.id, next)}
            specs={[...specs]}
            disabled={false}
            ctx={ctx}
            core={core}
          />
        </section>
      ))}
    </PanelGroup>
  );
}

const HALF_STEPS = 24;

export function ConvertOptions({
  convert,
}: {
  convert: Pick<
    ConvertGeneration,
    "caps" | "pitchSupport" | "mode" | "pitch" | "pitchAuto"
  >;
}) {
  const store = useAudioConvertStore.getState();
  const { caps, pitchSupport, mode, pitch, pitchAuto } = convert;
  const matched = pitchSupport.auto && pitchAuto;
  return (
    <>
      {caps && caps.modes.length > 1 && (
        <PanelSelect
          label="The recording is"
          value={mode}
          options={[
            ["speech", "Someone talking"],
            ["singing", "Someone singing"],
          ]}
          onChange={(next) =>
            store.setMode(next === "singing" ? "singing" : "speech")
          }
        />
      )}
      {pitchSupport.show && pitchSupport.auto && (
        <PanelSwitch
          label="As high or low as the new voice"
          checked={pitchAuto}
          onChange={store.setPitchAuto}
        />
      )}
      {pitchSupport.show && (!matched || pitchSupport.shiftWithAuto) && (
        <PanelSlider
          label={matched ? "Then higher or lower" : "Higher or lower"}
          hint="In half steps. 12 is one octave."
          value={pitch}
          min={-HALF_STEPS}
          max={HALF_STEPS}
          step={1}
          initial={0}
          onChange={(next) => store.setPitch(Math.round(next))}
        />
      )}
    </>
  );
}

export function CloneOptions({
  clone,
}: { clone: Pick<CloneGeneration, "languageShown" | "language"> }) {
  if (!clone.languageShown) return null;
  return (
    <PanelSelect
      label="Language"
      hint="What the text is written in."
      value={clone.language || AUTO_LANGUAGE}
      options={[
        [AUTO_LANGUAGE, "Any language"],
        ...languageNames(clone.language).map((name) => [name, name] as const),
      ]}
      onChange={(next) =>
        useAudioCloneStore
          .getState()
          .setLanguage(next === AUTO_LANGUAGE ? "" : next)
      }
    />
  );
}

export function MusicOptions({ music }: { music: MusicGeneration }) {
  const { rule } = music;
  const max = rule && rule.id !== "edit" ? variationsMax(rule) : null;
  if (!rule || rule.id === "edit" || max === null) return null;
  const mode = rule.id;
  return (
    <div className="grid gap-1.5">
      <PanelCount
        label="How many to make"
        hint="Each one is different. They are kept together, so you can choose."
        value={variationsFor(rule, music[mode].variations)}
        max={max}
        onChange={(variations) =>
          useAudioMusicStore.getState().patchDraft(mode, { variations })
        }
      />
      {music.reloadNotice && (
        <p className="text-ui-12 leading-normal text-muted-foreground">
          {music.reloadNotice}
        </p>
      )}
    </div>
  );
}
