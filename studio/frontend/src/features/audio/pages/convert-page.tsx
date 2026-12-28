// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import { ParamSlider } from "@/features/chat";
import { ComposerChip, ComposerSelect } from "@/features/create";
import type { ModelOption } from "@/features/model-picker/components/model-selector/types";
import {
  ArrowRight02Icon,
  ArrowUpDownIcon,
  ClosedCaptionIcon,
  MusicThreeIcon,
} from "@hugeicons/core-free-icons";
import { MicIcon } from "@/lib/mic-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ComponentProps, useEffect, useState } from "react";
import { type AudioGalleryClip, fetchAudioBlob } from "../api";
import { audioModelLabel } from "../audio-workspace-utils";
import { sourceFileUrl } from "../audio-run-request";
import {
  COMPOSER_FIELD_ACTION,
  COMPOSER_FIELD_INPUT,
  ComposerChips,
  ComposerField,
  TranscriberError,
} from "../components/composer-parts";
import { ABCompare } from "../components/convert-ab-compare";
import { Field, FieldLabel } from "../components/field";
import {
  AudioHistoryProvider,
  AudioSourceInput,
} from "../components/audio-source-input";
import {
  CONVERT_SOURCE_TEXT_FIELD_ID,
  type ConvertGeneration,
} from "../hooks/use-convert-generation";
import { useAudioConvertStore } from "../stores/audio-convert-store";
import { AudioToolPanels } from "../tools/tool-panel-host";
import { RecommendedModelPicks } from "../components/recommended-model-picks";
import { TtsFooter, TtsOutput, TtsRailFields } from "./tts-workspace";

type RailProps = Omit<
  ComponentProps<typeof TtsRailFields>,
  | "musicGeneration"
  | "prompt"
  | "setPrompt"
  | "toolPanels"
  | "inputs"
  | "claimedOptions"
  | "audioOptionSpecs"
>;

function ConvertInputs({
  convert,
  historyClips,
  disabled,
}: {
  convert: ConvertGeneration;
  historyClips: readonly AudioGalleryClip[];
  disabled: boolean;
}) {
  const store = useAudioConvertStore.getState();
  const { caps, source, pitchSupport } = convert;
  const maxMinutes = Math.round((caps?.source_max_seconds ?? 300) / 60);
  return (
    <AudioHistoryProvider value={historyClips}>
      <div className="grid items-center gap-1.5 @min-[44rem]/composer:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)]">
      <div data-tour="audio-convert-source">
        <AudioSourceInput
          id="convert-source"
          label="Recording"
          hint={`The speech or singing to convert. Converts the first ${maxMinutes} minutes.`}
          value={source}
          onChange={store.setSource}
          disabled={disabled}
          allowSavedVoice={false}
          handleRef={convert.sourceHandle}
          onStatusChange={convert.setSourceStatus}
          usesFirstSeconds={caps?.source_max_seconds ?? 300}
          maxRecordSeconds={caps?.source_max_seconds ?? 300}
          expiredMessage="This recording expired. Add it again."
          recordHint="Speak or sing what to convert."
        />
      </div>

      <HugeiconsIcon
        icon={ArrowRight02Icon}
        strokeWidth={1.75}
        aria-hidden="true"
        className="size-5 justify-self-center text-muted-foreground @max-[44rem]/composer:rotate-90"
      />

      <div data-tour="audio-convert-target">
        {caps?.target === "builtin" ? (
          <Field
            label="Target voice"
            htmlFor="convert-builtin-voice"
            hint="This model converts to its built-in voices only."
          >
            <Select
              value={convert.builtinVoice}
              onValueChange={store.setBuiltinVoice}
              disabled={disabled}
            >
              <SelectTrigger
                id="convert-builtin-voice"
                size="sm"
                className="w-full"
              >
                <SelectValue />
              </SelectTrigger>
              <SelectContent className="create-menu">
                {caps.builtin_voices.map((voice) => (
                  <SelectItem key={voice.id} value={voice.id}>
                    {voice.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </Field>
        ) : (
          <AudioSourceInput
            id="convert-target"
            label="Target voice"
            hint="A few seconds of the voice the recording should take."
            value={convert.target}
            onChange={store.setTarget}
            disabled={disabled}
            handleRef={convert.targetHandle}
            onStatusChange={convert.setTargetStatus}
            usesFirstSeconds={30}
            expiredMessage="This voice clip expired. Add it again."
          />
        )}
      </div>
      </div>

      <ComposerChips>
        {caps && caps.modes.length > 1 ? (
          <ComposerSelect
            icon={
              convert.mode === "singing" ? (
                <HugeiconsIcon
                  icon={MusicThreeIcon}
                  strokeWidth={1.75}
                  className="size-4"
                />
              ) : (
                <MicIcon className="size-4" />
              )
            }
            label="What the recording is"
            value={convert.mode}
            onChange={(mode) =>
              store.setMode(mode === "singing" ? "singing" : "speech")
            }
            disabled={disabled}
            options={[
              { value: "speech", label: "Speech" },
              { value: "singing", label: "Singing" },
            ]}
          />
        ) : null}
        {pitchSupport.show ? (
          <ComposerChip
            label="Pitch"
            icon={
              <HugeiconsIcon
                icon={ArrowUpDownIcon}
                strokeWidth={1.75}
                className="size-4"
              />
            }
            popover={
              <>
                {pitchSupport.auto ? (
                  <FieldLabel
                    htmlFor="convert-pitch-auto"
                    className="flex items-center justify-between gap-3 text-ui-13 font-medium text-foreground"
                  >
                    Match the target's pitch
                    <Switch
                      id="convert-pitch-auto"
                      checked={convert.pitchAuto}
                      disabled={disabled}
                      onCheckedChange={store.setPitchAuto}
                    />
                  </FieldLabel>
                ) : null}
                {pitchSupport.auto &&
                convert.pitchAuto &&
                !pitchSupport.shiftWithAuto ? (
                  <p className="text-ui-12 leading-normal text-muted-foreground">
                    Turn off to set the pitch shift yourself.
                  </p>
                ) : (
                  <ParamSlider
                    label={
                      pitchSupport.auto && convert.pitchAuto
                        ? "Extra shift"
                        : "Pitch"
                    }
                    value={convert.pitch}
                    min={-24}
                    max={24}
                    step={1}
                    disabled={disabled}
                    format={(v) => `${v > 0 ? "+" : ""}${v} st`}
                    info={
                      pitchSupport.auto && convert.pitchAuto
                        ? "Semitones added after matching the target's pitch, e.g. +12 to sing an octave up."
                        : "Semitones. +12 is an octave up; try -12 to +12 when the target voice is much lower or higher."
                    }
                    onChange={(next) => store.setPitch(Math.round(next))}
                  />
                )}
              </>
            }
          >
            {pitchSupport.auto && convert.pitchAuto
              ? "Matched pitch"
              : convert.pitch === 0
                ? "Same pitch"
                : `${convert.pitch > 0 ? "+" : ""}${convert.pitch} st`}
          </ComposerChip>
        ) : null}
      </ComposerChips>
    </AudioHistoryProvider>
  );
}

function SourceTextField({
  convert,
  disabled,
}: {
  convert: ConvertGeneration;
  disabled: boolean;
}) {
  const store = useAudioConvertStore.getState();
  const { transcriber, source } = convert;
  const sourceUsable =
    source !== null &&
    !convert.sourceExpired &&
    convert.sourceStatus.phase !== "uploading";
  if (convert.style !== "target") return null;
  return (
    <ComposerField
      htmlFor={CONVERT_SOURCE_TEXT_FIELD_ID}
      label="What's said in the recording"
      tag="Required"
      hint="Taking the target's style rebuilds the delivery from these words."
      action={
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className={COMPOSER_FIELD_ACTION}
          disabled={!sourceUsable || transcriber.transcribing || disabled}
          onClick={() => void transcriber.transcribe(source)}
        >
          <HugeiconsIcon icon={ClosedCaptionIcon} />
          {transcriber.transcribing ? "Transcribing…" : "Transcribe"}
        </Button>
      }
    >
      <Textarea
        id={CONVERT_SOURCE_TEXT_FIELD_ID}
        rows={1}
        value={convert.sourceText}
        disabled={transcriber.transcribing}
        aria-busy={transcriber.transcribing}
        onChange={(event) => store.setSourceText(event.target.value)}
        placeholder="Type the words in the recording, or press Transcribe."
        className={COMPOSER_FIELD_INPUT}
      />
      <TranscriberError
            error={transcriber.error}
            onRetry={() => void transcriber.transcribe(source)}
          />
    </ComposerField>
  );
}

export function ConvertRail({
  convert,
  historyClips,
  ...props
}: RailProps & {
  convert: ConvertGeneration;
  historyClips: readonly AudioGalleryClip[];
}) {
  const disabled = props.busy === "generating";
  const ctx = { ...convert.toolContext, convertMode: convert.mode };
  return (
    <TtsRailFields
      {...props}
      musicGeneration={false}
      prompt=""
      setPrompt={() => {}}
      audioOptionSpecs={convert.advancedOptionSpecs}
      claimedOptions={convert.claimedOptions}
      inputs={
        <ConvertInputs
          convert={convert}
          historyClips={historyClips}
          disabled={disabled}
        />
      }
      toolPanels={
        <>
          <AudioToolPanels
            workflow="convert"
            ctx={ctx}
            values={convert.toolValues}
            onChange={convert.handleToolValueChange}
            specs={convert.advancedOptionSpecs}
            disabled={disabled}
            core={{
              text: "",
              referenceText: convert.sourceText,
              hasReference: convert.source !== null,
            }}
          />
          <SourceTextField convert={convert} disabled={disabled} />
        </>
      }
    />
  );
}

export function ConvertFooter({
  convert,
  ...props
}: Omit<
  ComponentProps<typeof TtsFooter>,
  | "prompt"
  | "lyricsOptional"
  | "musicNeedsDescription"
  | "audioInstructions"
  | "handleGenerate"
> & { convert: ConvertGeneration }) {
  const notice =
    props.busy === null && props.blocker === null && !props.error
      ? (convert.switchNotice?.before ?? null)
      : null;
  return (
    <TtsFooter
      {...props}
      runLabel="Convert"
      note={notice}
      prompt="convert"
      lyricsOptional={false}
      musicNeedsDescription={false}
      audioInstructions=""
      handleGenerate={convert.handleGenerate}
    />
  );
}

function useSourceSide(clip: AudioGalleryClip | null): {
  src?: string;
  fileUrl?: string;
  unavailable?: string;
} {
  const savedUrl = clip?.source_saved
    ? `/api/inference/audio/gallery/${encodeURIComponent(clip.id)}/source/file`
    : null;
  const sourceId = clip?.source_clip_id ?? clip?.source_input_id ?? null;
  const kind = clip?.source_clip_id ? "clip" : "input";
  const [side, setSide] = useState<{
    src?: string;
    fileUrl?: string;
    unavailable?: string;
  }>({});
  useEffect(() => {
    if (!savedUrl && !sourceId) {
      setSide({ unavailable: "The source is not saved with this clip." });
      return;
    }
    let url: string | null = null;
    let cancelled = false;
    setSide({});
    // The saved copy is the prepared (mono, resampled, capped) input: prefer the live recording.
    const original = sourceId
      ? sourceFileUrl({ kind, id: sourceId, name: "", durationS: null })
      : null;
    let fileUrl = original ?? (savedUrl as string);
    const fetchSide = (): Promise<Blob> =>
      original
        ? fetchAudioBlob(original).catch((error) => {
            if (savedUrl) {
              fileUrl = savedUrl;
              return fetchAudioBlob(savedUrl);
            }
            throw error;
          })
        : fetchAudioBlob(savedUrl as string);
    fetchSide()
      .then((blob) => {
        if (cancelled) return;
        url = URL.createObjectURL(blob);
        setSide({ src: url, fileUrl });
      })
      .catch(() => {
        if (!cancelled)
          setSide({
            unavailable: "The source recording is no longer available.",
          });
      });
    return () => {
      cancelled = true;
      if (url) URL.revokeObjectURL(url);
    };
  }, [savedUrl, sourceId, kind]);
  return side;
}

export function ConvertOutput({
  modelReady,
  recommendedModels = [],
  onPickModel,
  ...props
}: Omit<
  ComponentProps<typeof TtsOutput>,
  "emptyText" | "clipBadge" | "emptyActions" | "renderPlayer"
> & {
  modelReady: boolean;
  recommendedModels?: readonly ModelOption[];
  onPickModel?: (id: string) => void;
}) {
  const compareSide = useAudioConvertStore((state) => state.compareSide);
  const setCompareSide = useAudioConvertStore((state) => state.setCompareSide);
  const sourceSide = useSourceSide(props.selectedClip);
  return (
    <TtsOutput
      {...props}
      clipBadge={(clip, place) =>
        place === "history" ? audioModelLabel(clip.model) : null
      }
      showCopyText={false}
      renderPlayer={(clip, src, focusRef) => (
        <ABCompare
          key={clip.id}
          ariaLabel="Compare the source and the converted voice"
          a={{ label: "Source", ...sourceSide }}
          b={{
            label: "Converted",
            src,
            fileUrl: `/api/inference/audio/gallery/${encodeURIComponent(clip.id)}/file`,
          }}
          side={compareSide === "source" ? "a" : "b"}
          onSideChange={(side) =>
            setCompareSide(side === "a" ? "source" : "converted")
          }
          playerRef={focusRef}
        />
      )}
      emptyActions={
        modelReady ? null : (
          <RecommendedModelPicks models={recommendedModels} onPick={onPickModel} />
        )
      }
      emptyTitle="Converted recordings will appear here"
      emptyText={
        modelReady
          ? "Add a recording and the voice it should take, then press Convert."
          : "Say it in one voice, hear it in another. Start with a model that can convert a voice."
      }
    />
  );
}
