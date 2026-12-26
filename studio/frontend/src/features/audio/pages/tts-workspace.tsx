// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ReactNode, memo, useState } from "react";
import {
  GalleryItemMenu,
} from "@/components/gallery-item-menu";
import { StripDropLine } from "@/components/gallery-strip-reorder";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Textarea } from "@/components/ui/textarea";
import { ParamSlider } from "@/features/chat";
import {
  AdvancedSettings,
  COMPOSER_INPUT,
  COMPOSER_NOTE,
  COMPOSER_RUN,
  PanelGroup,
  COMPOSER_STOP,
  RunArrow,
  keepPlace,
  ComposerPrompt,
  StopRing,
} from "@/features/create";
import { formatRelativeShort } from "@/features/hub/lib/format";
import { useSteadyActions } from "@/hooks/use-steady-actions";
import { PillTabs } from "@/features/model-picker/components/model-selector/pill-tabs";
import { useLibraryFavoritesStore } from "@/features/library/favorites-store";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  DiceFaces03Icon,
  FloppyDiskIcon,
  SparklesIcon,
} from "@hugeicons/core-free-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { PauseIcon } from "@/lib/media-control-icons";
import { PlayIcon } from "@/lib/play-icon";
import { AiSpeechIcon } from "@/lib/hugeicons-derived";
import { HugeiconsIcon } from "@hugeicons/react";
import { addAudioClipToProject, type AudioGalleryClip } from "../api";
import { splitAudioOptions } from "../audio-options";
import { AudioOptionFields } from "../audio-options-fields";
import {
  type audioGenerationPresentation,
  MINIMAX_MUSIC_DEFAULT_SECONDS,
  MINIMAX_MUSIC_FRAMES_PER_SECOND,
  MOSS_TTS_DEFAULT_SECONDS,
  MOSS_TTS_FRAMES_PER_SECOND,
} from "../audio-page-policy";
import {
  TTS_MAX_TOKENS,
} from "../audio-workspace-constants";
import { audioModelLabel, formatClipDuration } from "../audio-workspace-utils";
import {
  ClipCard,
  type ClipSendHandlers,
  ClipSendToMenu,
  PendingClipCard,
} from "../components/clip-card";
import { RailAdvanced } from "../components/rail-advanced";
import {
  CLIPS_LIST,
  CLIP_ROW,
  CLIP_ROW_DURATION,
  CLIP_ROW_ICON,
  CLIP_ROW_MENU,
  ClipStar,
  CLIP_ROW_SELECT,
  CLIP_ROW_TILE,
  ClipsCard,
  ClipsDeleteAll,
  ClipsCardEmpty,
} from "../components/clips-card";
import { MusicSendToMenuItems } from "../components/music-send-to";
import {
  VariationChips,
  VariationGroupRow,
} from "../components/variation-history";
import type { AudioHostState } from "../hooks/audio-host-state";
import type { AudioGallery } from "../hooks/use-audio-gallery";
import type { AudioModelSlot } from "../hooks/use-audio-model-slot";
import type { SpeechGeneration } from "../hooks/use-speech-generation";
import { useRowPreview } from "../hooks/use-row-preview";
import { historyRows, variationSiblings } from "../music/variation-groups";
import { type AudioWorkflowId, audioWorkflowTab, clipWorkflow } from "../workflows";

export interface GenerateAction {
  label: string;
  onClick: () => void;
  primary?: boolean;
}

export interface GenerateBlocker {
  reason: string;
  quiet?: boolean;
  actions?: GenerateAction[];
}

export function GenerateActions({ actions }: { actions?: GenerateAction[] }) {
  if (!actions?.length) return null;
  return (
    <>
      {actions.map((action, index) => (
        <span key={action.label}>
          {index === 0 ? " " : " or "}
          <Button
            type="button"
            variant="link"
            className="h-auto p-0 text-ui-11p5 font-medium text-foreground"
            onClick={action.onClick}
          >
            {action.label}
          </Button>
        </span>
      ))}
    </>
  );
}

export const AUDIO_NOTE_SLOT = cn(COMPOSER_NOTE, "order-1 empty:hidden");

export function BlockerNote({
  id,
  blocker,
}: {
  id: string;
  blocker: GenerateBlocker;
}) {
  const fix = blocker.actions?.find((action) => !action.primary);
  const leads = blocker.actions?.some((action) => action.primary);
  return (
    <p id={id} className={blocker.quiet ? "sr-only" : undefined}>
      {blocker.reason}
      {fix && !leads ? (
        <Button
          type="button"
          variant="link"
          className="ml-1.5 h-auto p-0 text-ui-12 font-medium text-foreground underline decoration-foreground/25 underline-offset-2"
          onClick={fix.onClick}
        >
          {fix.label}
        </Button>
      ) : null}
    </p>
  );
}

export function RunButton({
  label,
  shortcutLabel,
  blocker,
  describedBy,
  disabled,
  onRun,
  running,
}: {
  label: string;
  shortcutLabel: string;
  blocker: GenerateBlocker | null;
  describedBy?: string;
  disabled: boolean;
  onRun: () => void;
  running: {
    label: string;
    progress: number | null;
    onStop: (() => void) | null;
  } | null;
}) {
  if (running) {
    return (
      <Button
        type="button"
        variant="outline"
        className={COMPOSER_STOP}
        disabled={running.onStop === null}
        onClick={(event) => {
          keepPlace(event);
          running.onStop?.();
        }}
      >
        <StopRing progress={running.progress} />
        {running.label}
      </Button>
    );
  }
  if (blocker?.actions?.some((action) => action.primary)) {
    const others = blocker.actions.filter((action) => !action.primary);
    if (others.length === 0) return null;
    return (
      <DropdownMenu>
        <DropdownMenuTrigger asChild={true}>
          <Button
            type="button"
            variant="ghost"
            className="size-9 shrink-0 rounded-full p-0 text-muted-foreground hover:bg-wash-8 hover:text-foreground"
            aria-label="Suggestions"
            title="Suggestions"
          >
            <HugeiconsIcon
              icon={SparklesIcon}
              strokeWidth={1.75}
              className="size-4.5"
            />
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align="end"
          side="top"
          sideOffset={8}
          className="create-menu w-max"
        >
          {others.map((action) => (
            <DropdownMenuItem key={action.label} onSelect={action.onClick}>
              {action.label.charAt(0).toUpperCase() + action.label.slice(1)}
            </DropdownMenuItem>
          ))}
        </DropdownMenuContent>
      </DropdownMenu>
    );
  }
  return (
    <RunArrow
      label={label}
      hint={`${label} (${shortcutLabel})`}
      onClick={onRun}
      disabled={disabled}
      aria-describedby={describedBy}
      aria-keyshortcuts="Control+Enter Meta+Enter"
    />
  );
}

export function TtsRailFields({
  musicGeneration,
  prompt,
  setPrompt,
  toolPanels,
  audioDevice,
  busy,
  status,
  setAudioDeviceState,
  ttsLoaded,
  handleEject,
  samplingControls,
  audioOptionSpecs: allAudioOptionSpecs,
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
  inputs,
  claimedOptions,
}: Pick<
  SpeechGeneration,
  | "prompt"
  | "setPrompt"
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
  Pick<AudioHostState, "audioDevice" | "busy" | "status"> &
  Pick<AudioModelSlot, "handleEject"> & {
    musicGeneration: boolean;
    toolPanels: ReactNode;
    setAudioDeviceState: (next: string) => void;
    inputs?: ReactNode;
    claimedOptions?: ReadonlySet<string>;
  }) {
  const audioOptionSpecs = claimedOptions?.size
    ? allAudioOptionSpecs.filter((spec) => !claimedOptions.has(spec.name))
    : allAudioOptionSpecs;
  const { everyday, advanced } = splitAudioOptions(audioOptionSpecs);
  const optionFields = {
    values: audioOptionValues,
    onChange: handleAudioOptionChange,
    disabled: busy === "generating",
    family: status?.audio_family,
  };
  return (
    <>
      {inputs ?? (
        <ComposerPrompt
          hint={
            musicGeneration
              ? "Lyrics may use sections such as [verse] and [chorus]."
              : undefined
          }
          save={musicGeneration ? undefined : { text: prompt, kind: "audio" }}
        >
          <Textarea
            data-type-to-activate="prompt"
            id="audio-prompt"
            aria-label={musicGeneration ? "Lyrics" : "Text"}
            rows={2}
            value={prompt}
            onChange={(event) => setPrompt(event.target.value)}
            placeholder={
              musicGeneration
                ? "[verse]\nMorning light through the pines…\n\n[chorus]\n…"
                : "Type what to say"
            }
            className={cn(COMPOSER_INPUT, "min-h-18")}
          />
        </ComposerPrompt>
      )}
      {toolPanels}
      <RailAdvanced>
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
              disabled={busy !== null}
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
                { value: "auto", label: "GPU when available" },
                { value: "cpu", label: "CPU RAM" },
              ]}
            />
            {/* Phrased as the next load: another client may have loaded the model on the other device. */}
            <p className="text-ui-12 leading-normal text-muted-foreground">
              {audioDevice === "cpu"
                ? "New loads go into system RAM instead of the GPU. Slower to generate, and no GPU memory is used."
                : "New loads use the GPU when there is one, and the CPU otherwise."}
            </p>
        </PanelGroup>
        {advanced.length > 0 && (
          <AdvancedSettings
            changed={advanced.some(({ name }) => audioOptionValues[name] !== undefined)}
          >
            <div className="grid min-w-0 grid-cols-1 gap-4 [&_.panel-number-input]:-mr-3">
              <AudioOptionFields specs={advanced} {...optionFields} />
            </div>
          </AdvancedSettings>
        )}
      </RailAdvanced>
    </>
  );
}

export function TtsFooter({
  busy,
  generationPresentation,
  handleStopGeneration,
  handleGenerate,
  ttsLoaded,
  prompt,
  lyricsOptional,
  musicNeedsDescription,
  audioInstructions,
  blocker,
  shortcutLabel,
  error,
  elapsedSeconds,
  secondaryAction,
  note = null,
  runLabel = "Generate",
}: Pick<
  SpeechGeneration,
  | "handleGenerate"
  | "ttsLoaded"
  | "prompt"
  | "lyricsOptional"
  | "musicNeedsDescription"
  | "audioInstructions"
> &
  Pick<AudioHostState, "busy" | "handleStopGeneration"> & {
    generationPresentation: ReturnType<typeof audioGenerationPresentation>;
    blocker: GenerateBlocker | null;
    shortcutLabel: string;
    error: GenerateBlocker | null;
    elapsedSeconds: number | null;
    secondaryAction?: ReactNode;
    note?: ReactNode;
    runLabel?: string;
  }) {
  return (
    <>
      <div className={AUDIO_NOTE_SLOT}>
        {generationPresentation && busy === "generating" ? (
          <output aria-live="polite" aria-atomic="true">
            {generationPresentation.status}
            {elapsedSeconds !== null ? (
              <span className="ml-1.5 tabular-nums">
                {formatClipDuration(elapsedSeconds)}
              </span>
            ) : null}
          </output>
        ) : generationPresentation ? null : blocker ? (
          <BlockerNote id="audio-generate-blocker" blocker={blocker} />
        ) : error ? (
          <p role="alert" className="text-destructive">
            {error.reason}
            <GenerateActions actions={error.actions} />
          </p>
        ) : (
          note
        )}
      </div>
      <div className={cn(COMPOSER_RUN, "order-3")}>
        {secondaryAction}
        <RunButton
          label={runLabel}
          shortcutLabel={shortcutLabel}
          blocker={blocker}
          describedBy={blocker ? "audio-generate-blocker" : undefined}
          onRun={handleGenerate}
          disabled={
            busy !== null ||
            !ttsLoaded ||
            (!prompt.trim() && !lyricsOptional) ||
            (musicNeedsDescription && !audioInstructions.trim()) ||
            blocker !== null
          }
          running={
            generationPresentation
              ? {
                  label: generationPresentation.canStop
                    ? "Stop"
                    : generationPresentation.actionLabel,
                  progress: null,
                  onStop: generationPresentation.canStop
                    ? handleStopGeneration
                    : null,
                }
              : null
          }
        />
      </div>
    </>
  );
}

function HistoryRowMeta({
  model,
  time,
  badge,
}: {
  model: string;
  time: string;
  badge: string | null | undefined;
}) {
  const extra = badge && badge !== model ? badge : null;
  // Only model · time shows; anything extra (Clone's reference clip) is in the tooltip.
  return (
    <span
      className="truncate text-ui-11p5 text-muted-foreground"
      title={extra ?? undefined}
    >
      {model} · {time}
    </span>
  );
}

export function ClipMenuItems({
  clip,
  handlers,
  onSaveVoice,
  onUseTextAgain,
  useAgainLabel = "Use text again",
  onReuseSeed,
  onCopyText,
}: {
  clip: AudioGalleryClip;
  handlers: ClipSendHandlers;
  onSaveVoice: (clip: AudioGalleryClip) => void;
  onUseTextAgain: (clip: AudioGalleryClip) => void;
  useAgainLabel?: string;
  onReuseSeed?: (seed: number) => void;
  onCopyText?: (text: string) => void;
}) {
  const seed = clip.settings?.seed;
  return (
    <>
      <ClipSendToMenu handlers={handlers} />
      {clipWorkflow(clip) === "music" ? null : (
        <DropdownMenuItem onClick={() => onSaveVoice(clip)}>
          <HugeiconsIcon icon={FloppyDiskIcon} strokeWidth={1.75} className="size-icon" />
          Save as voice…
        </DropdownMenuItem>
      )}
      <DropdownMenuItem onClick={() => onUseTextAgain(clip)}>
        <HugeiconsIcon icon={SparklesIcon} strokeWidth={1.75} className="size-icon" />
        {useAgainLabel}
      </DropdownMenuItem>
      {onReuseSeed && typeof seed === "number" ? (
        <DropdownMenuItem onClick={() => onReuseSeed(seed)}>
          <HugeiconsIcon icon={DiceFaces03Icon} strokeWidth={1.75} className="size-icon" />
          Reuse seed
        </DropdownMenuItem>
      ) : null}
      {onCopyText ? (
        <DropdownMenuItem onClick={() => onCopyText(clip.prompt)}>
          <HugeiconsIcon icon={Copy01Icon} strokeWidth={1.75} className="size-icon" />
          Copy text
        </DropdownMenuItem>
      ) : null}
      <MusicSendToMenuItems clip={clip} />
    </>
  );
}

type ClipActions = Pick<
  AudioGallery,
  | "selectClip"
  | "handleArchiveClip"
  | "handleDeleteClip"
  | "handleDownloadClipById"
  | "handleCopyPrompt"
> & {
  togglePreview: ReturnType<typeof useRowPreview>["toggle"];
  tileProps: AudioGallery["historyReorder"]["tileProps"];
  toggleFavorite: (clip: AudioGalleryClip) => void;
  onUseTextAgain: (clip: AudioGalleryClip) => void;
  onReuseSeed?: (seed: number) => void;
  onSaveVoice: (clip: AudioGalleryClip) => void;
};

interface ClipMenuProps {
  clip: AudioGalleryClip;
  active: boolean;
  favorite: boolean;
  sendHandlersFor: (clip: AudioGalleryClip) => ClipSendHandlers;
  useAgainLabel: string;
  showCopyText: boolean;
  actions: ClipActions;
}

function ClipMenu({
  clip,
  variant,
  active,
  favorite,
  sendHandlersFor,
  useAgainLabel,
  showCopyText,
  actions,
}: ClipMenuProps & { variant: "row" | "toolbar" }) {
  const {
    toggleFavorite,
    handleArchiveClip,
    handleDeleteClip,
    handleDownloadClipById,
    handleCopyPrompt,
    onUseTextAgain,
    onReuseSeed,
    onSaveVoice,
  } = actions;
  return (
    <GalleryItemMenu
      variant={variant}
      noun="clip"
      active={active}
      favorite={favorite}
      archived={false}
      onToggleFavorite={() => toggleFavorite(clip)}
      onToggleArchive={() => void handleArchiveClip(clip.id)}
      onDelete={() => void handleDeleteClip(clip.id)}
      onDownload={() => void handleDownloadClipById(clip)}
      onAddToProject={(projectId) => addAudioClipToProject(clip.id, projectId)}
      leadingItems={
        <ClipMenuItems
          clip={clip}
          handlers={sendHandlersFor(clip)}
          onSaveVoice={onSaveVoice}
          onUseTextAgain={onUseTextAgain}
          useAgainLabel={useAgainLabel}
          onReuseSeed={onReuseSeed}
          onCopyText={showCopyText ? (text) => void handleCopyPrompt(text) : undefined}
        />
      }
    />
  );
}

const HistoryClipRow = memo(function HistoryClipRow({
  nested,
  selected,
  playing,
  dragging,
  dropEdge,
  time,
  badge,
  ...menuProps
}: ClipMenuProps & {
  nested: boolean | undefined;
  selected: boolean;
  playing: boolean;
  dragging: boolean;
  dropEdge: "before" | "after" | null;
  time: string;
  badge: string | null | undefined;
}) {
  const { clip, actions } = menuProps;
  return (
    // Shell, not a button: the dots menu is a button and cannot nest.
    <div
      {...actions.tileProps(clip.id)}
      className={cn(
        CLIP_ROW,
        selected && "bg-wash-3 hover:bg-wash-3",
        dragging && "opacity-40",
        nested && "ml-4",
      )}
    >
      {dropEdge && (
        <StripDropLine axis="y" edge={dropEdge} />
      )}
      <button
        type="button"
        title={playing ? "Pause" : "Play here"}
        aria-label={
          playing
            ? `Pause ${clip.prompt}`
            : `Play ${clip.prompt}`
        }
        onClick={() => void actions.togglePreview(clip.id)}
        className={cn(
          CLIP_ROW_TILE,
          "group/play relative transition-colors hover:bg-wash-8 hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
        )}
      >
        {playing ? (
          <HugeiconsIcon
            icon={PauseIcon}
            className="size-4 text-foreground"
          />
        ) : (
          <>
            <HugeiconsIcon
              icon={AiSpeechIcon}
              strokeWidth={1.75}
              className={cn(
                CLIP_ROW_ICON,
                "transition-opacity group-hover:opacity-0 group-focus-visible/play:opacity-0 pointer-coarse:opacity-0",
                selected && "text-foreground",
              )}
            />
            <PlayIcon className="absolute ml-px size-4 fill-current opacity-0 transition-opacity group-hover:opacity-100 group-focus-visible/play:opacity-100 pointer-coarse:opacity-100" />
          </>
        )}
      </button>
      <button
        type="button"
        onClick={() => actions.selectClip(clip.id)}
        aria-current={selected ? "true" : undefined}
        className={CLIP_ROW_SELECT}
      >
        <span className="grid min-w-0 flex-1 gap-0.5">
          <span
            title={clip.prompt}
            className={cn(
              "truncate text-ui-13",
              selected && "font-medium",
            )}
          >
            {clip.prompt}
          </span>
          <HistoryRowMeta
            model={audioModelLabel(clip.model)}
            time={time}
            badge={badge}
          />
        </span>
        {menuProps.favorite && <ClipStar />}
        <span className={CLIP_ROW_DURATION}>
          {formatClipDuration(clip.duration_s)}
        </span>
      </button>
      <span className={CLIP_ROW_MENU}>
        <ClipMenu variant="row" {...menuProps} />
      </span>
    </div>
  );
});

export function TtsOutput({
  clips,
  selectedClip,
  selectedClipSrc,
  retryClipSrc,
  srcById,
  peaksById,
  handleDownloadClip,
  handleDeleteClip,
  fallbackClip,
  handleDownloadFallbackClip,
  emptyTitle,
  emptyText,
  emptyActions,
  handleClearGallery,
  historyReorder,
  hasMore,
  loadMore,
  selectedId,
  selectClip,
  active,
  handleArchiveClip,
  handleDownloadClipById,
  onUseTextAgain,
  onReuseSeed,
  handleCopyPrompt,
  sendHandlersFor,
  onSaveVoice,
  pending,
  freshClipId,
  onFreshClipFocused,
  announcement,
  clipBadge,
  renderPlayer,
  selectedPlayer,
  useAgainLabel = "Use text again",
  showCopyText = true,
  workflow,
}: Pick<
  AudioGallery,
  | "srcById"
  | "peaksById"
  | "retryClipSrc"
  | "handleDownloadClip"
  | "handleDeleteClip"
  | "fallbackClip"
  | "handleDownloadFallbackClip"
  | "historyReorder"
  | "hasMore"
  | "loadMore"
  | "selectedId"
  | "selectClip"
  | "handleArchiveClip"
  | "handleDownloadClipById"
  | "handleCopyPrompt"
> &
  Pick<AudioHostState, "active"> & {
    workflow: AudioWorkflowId;
    clips: AudioGalleryClip[];
    selectedClip: AudioGalleryClip | null;
    selectedClipSrc: string | undefined;
    handleClearGallery: () => Promise<void>;
    onUseTextAgain: (clip: AudioGalleryClip) => void;
    /** Puts the seed a clip was made with into the next take. */
    onReuseSeed?: (seed: number) => void;
    sendHandlersFor: (clip: AudioGalleryClip) => ClipSendHandlers;
    onSaveVoice: (clip: AudioGalleryClip) => void;
    pending: {
      title: string;
      status: string;
      elapsedSeconds: number | null;
      canStop: boolean;
      onStop: () => void;
    } | null;
    emptyTitle?: string;
    emptyText: string;
    emptyActions?: ReactNode;
    freshClipId: string | null;
    onFreshClipFocused: () => void;
    announcement: string;
    /** short tag after a clip's text, such as the voice a clone used. */
    clipBadge?: (
      clip: AudioGalleryClip,
      place: "selected" | "history",
    ) => string | null;
    renderPlayer?: (
      clip: AudioGalleryClip,
      src: string,
      focusRef: ((element: HTMLElement | null) => void) | undefined,
    ) => ReactNode;
    useAgainLabel?: string;
    showCopyText?: boolean;
    selectedPlayer?: (
      clip: AudioGalleryClip,
      src: string,
      focusRef: ((element: HTMLElement | null) => void) | undefined,
    ) => ReactNode;
  }) {
  const focusFreshClip = (element: HTMLElement | null) => {
    if (!element) return;
    element.focus();
    onFreshClipFocused();
  };
  const customPlayer =
    selectedClip && selectedClipSrc && selectedPlayer
      ? selectedPlayer(
          selectedClip,
          selectedClipSrc,
          selectedClip.id === freshClipId ? focusFreshClip : undefined,
        )
      : null;
  const [openGroups, setOpenGroups] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const toggleGroup = (groupId: string) =>
    setOpenGroups((open) => {
      const next = new Set(open);
      if (!next.delete(groupId)) next.add(groupId);
      return next;
    });
  const siblings = variationSiblings(clips, selectedClip?.id ?? null);
  const tab = audioWorkflowTab(workflow);
  // The player is the selected clip's expanded row, so the list below leaves it out.
  const listRows = historyRows(clips, openGroups).filter(
    ({ clip, header }) => header || !selectedClip || clip.id !== selectedClip.id,
  );
  const rowPreview = useRowPreview(
    srcById,
    active,
    listRows.flatMap(({ clip, header }) => (header ? [] : [clip.id])),
  );
  const starred = useLibraryFavoritesStore((s) => s.ids);
  const isFavorite = (clip: AudioGalleryClip) => starred.has(`audio:${clip.id}`);
  const actions = useSteadyActions({
    selectClip,
    togglePreview: rowPreview.toggle,
    tileProps: historyReorder.tileProps,
    toggleFavorite: (clip: AudioGalleryClip) =>
      void useLibraryFavoritesStore.getState().setFavorite(`audio:${clip.id}`, !isFavorite(clip)),
    handleArchiveClip,
    handleDeleteClip,
    handleDownloadClipById,
    handleCopyPrompt,
    onUseTextAgain,
    onReuseSeed,
    onSaveVoice,
  });
  const menuProps = { active, sendHandlersFor, useAgainLabel, showCopyText, actions };
  const clipMenu = (clip: AudioGalleryClip, variant: "row" | "toolbar") => (
    <ClipMenu clip={clip} variant={variant} favorite={isFavorite(clip)} {...menuProps} />
  );
  return (
    <>
      <output aria-live="polite" aria-atomic="true" className="sr-only">
        {announcement}
      </output>
      <ClipsCard
        label={clips.length > 0 ? "Clips" : tab.heading}
        title="Clips"
        bare={clips.length === 0 && !pending && !selectedClip && !fallbackClip}
        count={clips.length}
        countMore={hasMore}
        action={
          clips.length > 0 ? (
            <ClipsDeleteAll noun="clips" active={active} onConfirm={handleClearGallery} />
          ) : null
        }
      >
        {pending ? (
          <PendingClipCard {...pending} />
        ) : selectedClip ? (
          <div
            className="flex w-full shrink-0 flex-col gap-2"
            onErrorCapture={(event) => {
              // Only this clip's link: source players and a previous selection's late errors are not ours to retry.
              const media = event.target;
              if (
                selectedClipSrc &&
                media instanceof HTMLMediaElement &&
                media.getAttribute("src") === selectedClipSrc
              ) {
                retryClipSrc(selectedClip, selectedClipSrc);
              }
            }}
          >
            <ClipCard
              // Keyed per clip: a reused player kept the old clip's position.
              key={selectedClip.id}
              variations={
                <VariationChips
                  siblings={siblings}
                  selectedId={selectedClip.id}
                  onSelect={selectClip}
                />
              }
              title={selectedClip.prompt}
              model={selectedClip.model}
              createdAt={selectedClip.created_at}
              durationS={selectedClip.duration_s}
              src={selectedClipSrc ?? null}
              peaks={peaksById.get(selectedClip.id) ?? null}
              onDownload={
                srcById[selectedClip.id]
                  ? () => handleDownloadClip(selectedClip)
                  : null
              }
              menu={clipMenu(selectedClip, "toolbar")}
              player={
                customPlayer ??
                (renderPlayer && selectedClipSrc
                  ? renderPlayer(
                      selectedClip,
                      selectedClipSrc,
                      selectedClip.id === freshClipId ? focusFreshClip : undefined,
                    )
                  : undefined)
              }
              status={clipBadge?.(selectedClip, "selected") ?? undefined}
              focusOnMount={selectedClip.id === freshClipId}
              onFocused={onFreshClipFocused}
            />
          </div>
        ) : fallbackClip ? (
          <ClipCard
            title={fallbackClip.prompt}
            model={fallbackClip.model}
            durationS={null}
            src={fallbackClip.url}
            peaks={null}
            onDownload={handleDownloadFallbackClip}
            status={
              fallbackClip.saved
                ? "saved, waiting for the gallery"
                : "not saved to the gallery"
            }
          />
        ) : (
          <ClipsCardEmpty
            icon={tab.icon}
            title={emptyTitle}
            text={emptyText}
            actions={emptyActions}
          />
        )}
      {listRows.length > 0 ? (
          <div
            {...historyReorder.stripProps}
            className={CLIPS_LIST}
            onScroll={(event) => {
              const el = event.currentTarget;
              if (
                hasMore &&
                el.scrollTop + el.clientHeight >= el.scrollHeight - 40
              ) {
                void loadMore();
              }
            }}
          >
            {listRows.map(({ clip, header, nested }) =>
              header ? (
                <VariationGroupRow
                  key={`group:${header.groupId}`}
                  clips={header.clips}
                  open={header.open}
                  selected={header.clips.some((item) => item.id === selectedId)}
                  onToggle={() => toggleGroup(header.groupId)}
                />
              ) : (
                <HistoryClipRow
                  key={clip.id}
                  clip={clip}
                  nested={nested}
                  selected={clip.id === selectedId}
                  playing={rowPreview.playingId === clip.id}
                  dragging={historyReorder.draggingId === clip.id}
                  dropEdge={historyReorder.cue?.id === clip.id ? historyReorder.cue.edge : null}
                  time={formatRelativeShort(clip.created_at)}
                  badge={clipBadge?.(clip, "history")}
                  favorite={isFavorite(clip)}
                  {...menuProps}
                />
              ),
            )}
          </div>
      ) : null}
      </ClipsCard>
    </>
  );
}
