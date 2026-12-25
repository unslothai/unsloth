// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Textarea } from "@/components/ui/textarea";
import { ParamSlider } from "@/features/chat";
import {
  COMPOSER_INPUT,
  ComposerChip,
  ComposerPrompt,
  ComposerToggle,
} from "@/features/create";
import { PillTabs } from "@/features/model-picker/components/model-selector/pill-tabs";
import {
  Clock01Icon,
  Layers01Icon,
  TextAlignLeft01Icon,
} from "@hugeicons/core-free-icons";
import { MicIcon } from "@/lib/mic-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ComponentProps, useState } from "react";
import type { AudioGalleryClip } from "../api";
import { formatClipDuration } from "../audio-workspace-utils";
import { AudioHistoryProvider } from "../components/audio-source-input";
import { ComposerChips } from "../components/composer-parts";
import { LyricsEditor } from "../components/lyrics-editor";
import { MusicEditInputs } from "../components/music-edit-inputs";
import { useNextExample } from "../components/prompt-examples";
import type { MusicGeneration } from "../hooks/use-music-generation";
import {
  MUSIC_EXAMPLES,
  durationLabel,
  exampleLyrics,
  instrumentalChoice,
  lyricsShown,
  musicDurationFor,
  musicModeHint,
  musicModeLabel,
  variationsMax,
} from "../music/music-policy";
import type { MusicMode, MusicModeRule } from "../music/music-types";
import { useAudioMusicStore } from "../stores/audio-music-store";
import { TtsRailFields } from "./tts-workspace";

export const MUSIC_DESCRIPTION_FIELD_ID = "music-description";
export const MUSIC_LYRICS_FIELD_ID = "music-lyrics";
export const MUSIC_SFX_FIELD_ID = "music-sfx-prompt";

function RunChips({
  rule,
  music,
  mode,
  disabled,
}: {
  rule: MusicModeRule;
  music: MusicGeneration;
  mode: "song" | "sfx";
  disabled: boolean;
}) {
  const patch = useAudioMusicStore.getState().patchDraft;
  const draft = music[mode];
  const duration = rule.duration;
  const seconds = duration
    ? (musicDurationFor(rule, draft.durationS) ?? duration.default)
    : null;
  const max = variationsMax(rule);
  const takes = Math.min(max ?? 1, Math.max(1, draft.variations));
  return (
    <>
      {duration && seconds !== null ? (
        <ComposerChip
          label="Length"
          icon={
            <HugeiconsIcon
              icon={Clock01Icon}
              strokeWidth={1.75}
              className="size-4"
            />
          }
          popover={
            <ParamSlider
              label={durationLabel(rule)}
              value={seconds}
              min={duration.min}
              max={duration.max}
              step={1}
              valueSize={6}
              disabled={disabled}
              onChange={(durationS) => patch(mode, { durationS })}
              info={
                duration.approximate
                  ? "This model aims for the length; the song may end a little earlier or later."
                  : `Between ${duration.min} and ${duration.max} seconds.`
              }
            />
          }
        >
          {formatClipDuration(seconds)}
        </ComposerChip>
      ) : null}
      {max !== null ? (
        <ComposerChip
          label="Variations"
          icon={
            <HugeiconsIcon
              icon={Layers01Icon}
              strokeWidth={1.75}
              className="size-4"
            />
          }
          popover={
            <>
              <ParamSlider
                label="Variations"
                value={takes}
                min={1}
                max={max}
                step={1}
                valueSize={2}
                disabled={disabled}
                onChange={(variations) => patch(mode, { variations })}
                commitWhileDragging
                info="Several takes of the same request, kept together in history."
              />
              {music.reloadNotice ? (
                <p className="text-ui-12 leading-normal text-muted-foreground">
                  {music.reloadNotice}
                </p>
              ) : null}
            </>
          }
        >
          {takes === 1 ? "1 take" : `${takes} takes`}
        </ComposerChip>
      ) : null}
    </>
  );
}

function SongInputs({
  rule,
  music,
  lyrics,
  setLyrics,
  description,
  setDescription,
  disabled,
}: {
  rule: MusicModeRule;
  music: MusicGeneration;
  lyrics: string;
  setLyrics: (next: string) => void;
  description: string;
  setDescription: (next: string) => void;
  disabled: boolean;
}) {
  const patch = useAudioMusicStore.getState().patchDraft;
  const instrumental = instrumentalChoice(rule, music.song.instrumental);
  const showLyrics = lyricsShown(rule, instrumental.value);
  const required = rule.lyrics === "required";
  const [writing, setWriting] = useState(false);
  const nextExample = useNextExample(
    instrumental.value
      ? MUSIC_EXAMPLES.instrumental
      : MUSIC_EXAMPLES.description,
  );
  return (
    <>
      <ComposerPrompt
        onExample={
          description.trim() || disabled
            ? undefined
            : () => setDescription(nextExample())
        }
        onClear={description ? () => setDescription("") : undefined}
      >
        <Textarea
          data-type-to-activate="prompt"
          id={MUSIC_DESCRIPTION_FIELD_ID}
          aria-label="Description"
          rows={1}
          value={description}
          disabled={disabled}
          onChange={(event) => setDescription(event.target.value)}
          placeholder={
            instrumental.value
              ? "Describe the music: genre, mood, instruments and tempo"
              : "Describe the song: genre, mood, instruments and voice"
          }
          className={COMPOSER_INPUT}
        />
      </ComposerPrompt>
      {showLyrics && (writing || required || lyrics.trim()) ? (
        <LyricsEditor
          id={MUSIC_LYRICS_FIELD_ID}
          label="Lyrics"
          optional={!required}
          value={lyrics}
          onChange={setLyrics}
          sectionCase={rule.section_case}
          disabled={disabled}
          placeholder={exampleLyrics(
            rule.section_case,
            "Morning light through the pines…\n\n…",
          )}
          onExample={
            lyrics.trim()
              ? undefined
              : () =>
                  setLyrics(
                    exampleLyrics(
                      rule.section_case,
                      MUSIC_EXAMPLES.lyrics[0].text,
                    ),
                  )
          }
        />
      ) : null}
      <ComposerChips>
        {instrumental.shown ? (
          <ComposerToggle
            id="music-instrumental"
            icon={<MicIcon className="size-4" />}
            label="Instrumental"
            title={
              instrumental.reason ?? "No vocals; the lyrics are kept for later."
            }
            on={instrumental.value}
            disabled={disabled || !instrumental.enabled}
            onChange={(checked) => patch("song", { instrumental: checked })}
          />
        ) : null}
        {showLyrics && !required && !lyrics.trim() ? (
          <ComposerToggle
            icon={
              <HugeiconsIcon
                icon={TextAlignLeft01Icon}
                strokeWidth={1.75}
                className="size-4"
              />
            }
            label="Lyrics"
            title="Write what is sung"
            on={writing}
            disabled={disabled}
            onChange={setWriting}
          />
        ) : null}
        <RunChips rule={rule} music={music} mode="song" disabled={disabled} />
      </ComposerChips>
    </>
  );
}

function SfxInputs({
  rule,
  music,
  disabled,
}: {
  rule: MusicModeRule;
  music: MusicGeneration;
  disabled: boolean;
}) {
  const patch = useAudioMusicStore.getState().patchDraft;
  const nextExample = useNextExample(MUSIC_EXAMPLES.sfx);
  const { prompt } = music.sfx;
  return (
    <>
      <ComposerPrompt
        onExample={
          prompt.trim() || disabled
            ? undefined
            : () => patch("sfx", { prompt: nextExample() })
        }
        onClear={prompt ? () => patch("sfx", { prompt: "" }) : undefined}
      >
        <Textarea
          id={MUSIC_SFX_FIELD_ID}
          aria-label="Sound"
          rows={1}
          value={prompt}
          disabled={disabled}
          onChange={(event) => patch("sfx", { prompt: event.target.value })}
          placeholder="Describe the sound, and where it is heard"
          className={COMPOSER_INPUT}
        />
      </ComposerPrompt>
      <ComposerChips>
        <RunChips rule={rule} music={music} mode="sfx" disabled={disabled} />
      </ComposerChips>
    </>
  );
}

export function MusicStudioInputs({
  music,
  lyrics,
  setLyrics,
  description,
  setDescription,
  historyClips,
  disabled,
}: {
  music: MusicGeneration;
  lyrics: string;
  setLyrics: (next: string) => void;
  description: string;
  setDescription: (next: string) => void;
  historyClips: readonly AudioGalleryClip[];
  disabled: boolean;
}) {
  const { capabilities, rule } = music;
  if (!capabilities || !rule) return null;
  const modes = capabilities.modes.map((mode) => mode.id);
  return (
    <AudioHistoryProvider value={historyClips}>
      {/* One mode has nothing to pick, and the page subtitle already says what it makes. */}
      {modes.length > 1 ? (
        <PillTabs
          ariaLabel="What to make"
          value={rule.id}
          onValueChange={(mode) => music.setMusicMode(mode as MusicMode)}
          disabled={disabled}
          fit={true}
          compact={true}
          className="self-start [&>button]:px-3"
          tabs={capabilities.modes.map((mode) => ({
            value: mode.id,
            label: musicModeLabel(mode),
            title: musicModeHint(mode),
          }))}
        />
      ) : rule.id === "song" && rule.instrumental === "always" ? (
        <p className="text-ui-12 leading-normal text-muted-foreground">
          {musicModeHint(rule)}
        </p>
      ) : null}
      {rule.id === "song" ? (
        <SongInputs
          rule={rule}
          music={music}
          lyrics={lyrics}
          setLyrics={setLyrics}
          description={description}
          setDescription={setDescription}
          disabled={disabled}
        />
      ) : rule.id === "sfx" ? (
        <SfxInputs rule={rule} music={music} disabled={disabled} />
      ) : (
        <MusicEditInputs
          rule={rule}
          draft={music.edit}
          onChange={(patch) =>
            useAudioMusicStore.getState().patchDraft("edit", patch)
          }
          disabled={disabled}
          onSourceStatusChange={music.setSourceStatus}
          sourceHandleRef={music.sourceHandle}
        />
      )}
    </AudioHistoryProvider>
  );
}

export function MusicRail({
  music,
  historyClips,
  description,
  setDescription,
  ...props
}: Omit<ComponentProps<typeof TtsRailFields>, "musicGeneration"> & {
  music?: MusicGeneration;
  historyClips?: readonly AudioGalleryClip[];
  description?: string;
  setDescription?: (next: string) => void;
}) {
  if (!music?.studio || !setDescription) {
    return <TtsRailFields {...props} musicGeneration={true} />;
  }
  return (
    <TtsRailFields
      {...props}
      musicGeneration={false}
      samplingControls={false}
      inputs={
        <MusicStudioInputs
          music={music}
          lyrics={props.prompt}
          setLyrics={props.setPrompt}
          description={description ?? ""}
          setDescription={setDescription}
          historyClips={historyClips ?? []}
          disabled={props.busy === "generating"}
        />
      }
    />
  );
}
