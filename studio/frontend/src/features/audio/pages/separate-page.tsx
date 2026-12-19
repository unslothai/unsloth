// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { RecommendedModelPicks } from "../components/recommended-model-picks";
import { audioWorkflowTab } from "../workflows";
import {
  GalleryItemMenu,
  GalleryPinBadge,
} from "@/components/gallery-item-menu";
import { GalleryItemMetadata } from "@/components/gallery-item-metadata";
import { useLibrarySettingsStore } from "@/features/library";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import type { ModelOption } from "@/features/model-picker/components/model-selector/types";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import {
  DropdownMenuItem,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
} from "@/components/ui/dropdown-menu";
import { Download01Icon, FloppyDiskIcon } from "@hugeicons/core-free-icons";
import { AiSpeechIcon } from "@/lib/hugeicons-derived";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ComponentProps, type ReactNode, useEffect, useMemo, useState } from "react";
import {
  type AudioGalleryClip,
  addAudioClipToProject,
  fetchAudioBlob,
  setAudioClipFlags,
} from "../api";
import { audioCppModelFor } from "../audio-cpp-catalog";
import { audioModelLabel, formatClipDuration } from "../audio-workspace-utils";
import {
  AudioHistoryProvider,
  AudioSourceInput,
} from "../components/audio-source-input";
import { StemMixer } from "../components/stem-mixer";
import type { SendTarget } from "../components/stem-mixer-types";
import { stemFileName, stemZipName, zipStems } from "../components/stem-zip";
import type { AudioHostState } from "../hooks/audio-host-state";
import type { AudioGallery } from "../hooks/use-audio-gallery";
import {
  SEPARATE_TRACK_EXPIRED_MESSAGE,
  type SeparateGeneration,
} from "../hooks/use-separate-generation";
import { useStemSources } from "../hooks/use-stem-sources";
import { STEM_SAVE_VOICE_TARGET, STEM_SEND_TARGETS } from "../send-targets";
import { saveAudio } from "../save-audio";
import {
  SEPARATE_MAX_SECONDS,
  separateAnnouncement,
  separateEmptyTitle,
  separatePresentation,
  separateVerb,
} from "../separate-policy";
import {
  SEPARATION_STEMS_BY_FAMILY,
  type SeparationGroup,
  groupSeparationClips,
  separationGroupSummary,
  stemLabel,
} from "../separation-stems";
import { useAudioSeparateStore } from "../stores/audio-separate-store";
import { AudioToolPanels } from "../tools/tool-panel-host";
import {
  CLIP_ICON_COLUMN,
  CLIP_ROW,
  CLIP_ROW_DURATION,
  CLIP_ROW_ICON,
  CLIP_ROW_MENU,
  CLIP_ROW_PIN,
  CLIP_ROW_SELECT,
  CLIP_ROW_TILE,
  ClipsDeleteAll,
  CLIPS_LIST,
  CLIPS_TITLE_INSET,
  CLIPS_TOP_ROW,
  ClipsCard,
  ClipsCardEmpty,
} from "../components/clips-card";
import { TtsFooter, TtsRailFields } from "./tts-workspace";

export function separateOutputStems(
  family: string | null | undefined,
  modelId: string | null | undefined,
  output: string | null = null,
): readonly string[] | null {
  // A loaded filter names its one output (MossFormer2's depends on the file loaded).
  if (output) return [output];
  const known = family ? SEPARATION_STEMS_BY_FAMILY[family] : undefined;
  if (known) return known.stems;
  const stems = audioCppModelFor(modelId)?.stems;
  return stems ?? null;
}

type RailProps = Omit<
  ComponentProps<typeof TtsRailFields>,
  | "musicGeneration"
  | "prompt"
  | "setPrompt"
  | "toolPanels"
  | "inputs"
  | "claimedOptions"
  | "samplingControls"
  | "audioOptionSpecs"
>;

function StemChips({ stems }: { stems: readonly string[] }) {
  return (
    <div className="grid gap-1">
      <span className="text-ui-13 font-medium text-foreground">
        {stems.length === 1 ? "Output" : "Outputs"}
      </span>
      <p className="text-ui-12 leading-normal text-muted-foreground">
        {stems.map(stemLabel).join(" · ")}
      </p>
    </div>
  );
}

function SeparateInputs({
  separate,
  historyClips,
  disabled,
  pageModelLoaded,
  pageModelId,
}: {
  separate: SeparateGeneration;
  historyClips: readonly AudioGalleryClip[];
  disabled: boolean;
  pageModelLoaded: boolean;
  pageModelId: string | null;
}) {
  const setSource = useAudioSeparateStore((state) => state.setSource);
  const outputs = separateOutputStems(
    pageModelLoaded ? separate.family : null,
    pageModelId,
    pageModelLoaded ? separate.output : null,
  );
  return (
    <AudioHistoryProvider value={historyClips}>
      <div data-tour="audio-separate-source">
        <AudioSourceInput
          id="separate-source"
          label="Recording"
          hint="A song, a voice memo or any audio. Up to 10 minutes."
          value={separate.source}
          onChange={setSource}
          disabled={disabled}
          allowSavedVoice={false}
          usesFirstSeconds={null}
          expiredMessage={SEPARATE_TRACK_EXPIRED_MESSAGE}
          recordHint="Record up to 10 minutes."
          // A second under the cap: the timer fires late, and the server allows no overrun.
          maxRecordSeconds={SEPARATE_MAX_SECONDS - 1}
          handleRef={separate.sourceHandle}
          onStatusChange={separate.setSourceStatus}
        />
      </div>
      {outputs ? <StemChips stems={outputs} /> : null}
      {pageModelLoaded ? null : (
        <p className="text-ui-12 leading-normal text-muted-foreground">
          Loading a model here replaces the model in the main slot.
        </p>
      )}
      {pageModelLoaded && separate.cpuWarning ? (
        <p className="text-ui-12 leading-normal text-muted-foreground">
          {separate.cpuWarning}
        </p>
      ) : null}
    </AudioHistoryProvider>
  );
}

export function SeparateRail({
  separate,
  historyClips,
  pageModelLoaded,
  pageModelId,
  audioOptionSpecs,
  ...props
}: RailProps & {
  separate: SeparateGeneration;
  historyClips: readonly AudioGalleryClip[];
  pageModelLoaded: boolean;
  pageModelId: string | null;
  audioOptionSpecs: ComponentProps<typeof TtsRailFields>["audioOptionSpecs"];
}) {
  const disabled = props.busy === "generating";
  return (
    <TtsRailFields
      {...props}
      musicGeneration={false}
      prompt=""
      setPrompt={() => {}}
      samplingControls={false}
      audioOptionSpecs={audioOptionSpecs}
      inputs={
        <SeparateInputs
          separate={separate}
          historyClips={historyClips}
          disabled={disabled}
          pageModelLoaded={pageModelLoaded}
          pageModelId={pageModelId}
        />
      }
      toolPanels={
        <AudioToolPanels
          workflow="separate"
          ctx={separate.toolContext}
          values={separate.toolValues}
          onChange={separate.handleToolValueChange}
          specs={[]}
          disabled={disabled}
          core={{ text: "" }}
        />
      }
    />
  );
}

export function SeparateFooter({
  separate,
  generationPresentation,
  generationPhase,
  ...props
}: Omit<
  ComponentProps<typeof TtsFooter>,
  | "prompt"
  | "lyricsOptional"
  | "musicNeedsDescription"
  | "audioInstructions"
  | "handleGenerate"
  | "secondaryAction"
> & {
  separate: SeparateGeneration;
  generationPhase: string | null;
}) {
  const presentation = separatePresentation(
    generationPresentation,
    generationPhase,
    separate.reloading,
    separate.pendingRun?.goal ?? separate.goal,
  );
  const ready =
    props.ttsLoaded && props.blocker === null && props.busy === null;
  return (
    <div className="flex w-full flex-col items-center gap-1.5">
      <TtsFooter
        {...props}
        generationPresentation={presentation}
        prompt=""
        lyricsOptional={true}
        musicNeedsDescription={false}
        audioInstructions=""
        handleGenerate={separate.handleGenerate}
      />
      {ready && !presentation && !props.error ? (
        <p className="text-center text-ui-12 leading-normal text-muted-foreground">
          {separate.willReload
            ? "Reloads the model with the new overlap first (a few seconds). "
            : ""}
          {separate.estimateSeconds !== null && !separate.cpuWarning ? (
            <>
              About{" "}
              <span className="font-mono tabular-nums">
                {separate.estimateSeconds}
              </span>{" "}
              s on the GPU.
            </>
          ) : null}
        </p>
      ) : null}
    </div>
  );
}

function downloadGroup(group: SeparationGroup) {
  // Each stem is fetched when the zip reaches it, so a long song never holds every stem at once.
  const files = group.stems.map((clip) => ({
    name: stemFileName(group.title, stemLabel(clip.role ?? "")),
    blob: () => fetchAudioBlob(clip.url),
  }));
  return saveAudio(stemZipName(group.title), null, () => zipStems(files));
}

/** keyed by group so each mixer starts from its own clock. */
function stemSendName(title: string, role: string | null | undefined): string {
  return `${title.replace(/\.[a-z0-9]{2,4}$/i, "")} - ${stemLabel(role ?? "")}`;
}

function SelectedSeparation({
  group,
  autoFocus,
  active,
  actions,
  onSendStem,
}: {
  group: SeparationGroup;
  autoFocus: boolean;
  active: boolean;
  actions: ReactNode;
  onSendStem: (
    target: SendTarget,
    clip: AudioGalleryClip,
    name: string,
  ) => void;
}) {
  const inputs = useMemo(
    () => group.stems.map((clip) => ({ clipId: clip.id, url: clip.url })),
    [group.stems],
  );
  const [attempt, setAttempt] = useState(0);
  const sources = useStemSources(inputs, attempt);
  // Stable while the group and its fetched audio are, so the transport keeps its players.
  const stems = useMemo(
    () =>
      group.stems.map((clip) => ({
        clipId: clip.id,
        role: clip.role ?? clip.id,
        label: stemLabel(clip.role ?? ""),
        src: sources.srcById[clip.id] ?? null,
        failed: sources.failedIds.includes(clip.id),
        durationS: clip.duration_s,
        peaks: sources.peaksById[clip.id] ?? null,
      })),
    [group.stems, sources.srcById, sources.peaksById, sources.failedIds],
  );
  return (
    <>
      <StemMixer
        groupId={group.groupId}
        title={group.title}
        subtitle={audioModelLabel(group.model)}
        stems={stems}
        autoFocus={autoFocus}
        active={active}
        actions={actions}
        sendTargets={STEM_SEND_TARGETS}
        onDownloadStem={(clipId) => {
          const clip = group.stems.find((item) => item.id === clipId);
          const src = sources.srcById[clipId];
          if (!clip || !src) return;
          void saveAudio(
            stemFileName(group.title, stemLabel(clip.role ?? "")),
            src,
            () => fetchAudioBlob(clip.url),
          );
        }}
        onDownloadAll={() => void downloadGroup(group)}
        onSend={(target, clipId) => {
          const clip = group.stems.find((item) => item.id === clipId);
          if (!clip) return;
          onSendStem(target, clip, stemSendName(group.title, clip.role));
        }}
      />
      {sources.failedIds.length > 0 ? (
        <p role="alert" className="mt-2 text-ui-11p5 text-muted-foreground">
          Could not load {sources.failedIds.length} of {group.stems.length}{" "}
          stems.{" "}
          <Button
            variant="link"
            size="sm"
            className="h-auto p-0"
            onClick={() => setAttempt((n) => n + 1)}
          >
            Try again
          </Button>
        </p>
      ) : null}
    </>
  );
}

export function SeparateOutput({
  clips,
  selectedId,
  selectClip,
  fallbackClip,
  handleDownloadFallbackClip,
  handleDeleteClip,
  handleDeleteGroup,
  handleArchiveClip,
  handleTogglePin,
  handleClearGallery,
  hasMore,
  loadMore,
  active,
  modelReady,
  recommendedModels = [],
  onPickModel,
  separate,
  onSendStem,
}: Pick<
  AudioGallery,
  | "selectedId"
  | "selectClip"
  | "fallbackClip"
  | "handleDownloadFallbackClip"
  | "handleDeleteClip"
  | "handleDeleteGroup"
  | "handleArchiveClip"
  | "handleTogglePin"
  | "hasMore"
  | "loadMore"
> &
  Pick<AudioHostState, "active"> & {
    clips: AudioGalleryClip[];
    handleClearGallery: () => Promise<void>;
    modelReady: boolean;
    recommendedModels?: readonly ModelOption[];
    onPickModel?: (id: string) => void;
    separate: SeparateGeneration;
    onSendStem: (
      target: SendTarget,
      clip: AudioGalleryClip,
      name: string,
    ) => void;
  }) {
  const groups = useMemo(
    () => groupSeparationClips(clips, hasMore),
    [clips, hasMore],
  );
  const showGalleryMetadata = useLibrarySettingsStore((state) => state.showGalleryMetadata);
  // The hidden oldest run waits on the next page; a short list never scrolls, so fetch it here.
  const tailHidden = useMemo(
    () => hasMore && groupSeparationClips(clips).length > groups.length,
    [clips, hasMore, groups],
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: each loaded page re-checks, in case the run is still cut.
  useEffect(() => {
    if (tailHidden) void loadMore();
  }, [tailHidden, clips, loadMore]);
  const selected =
    groups.find((group) =>
      group.stems.some((clip) => clip.id === selectedId),
    ) ?? null;
  const { lastResult, clearLastResult, pendingRun } = separate;
  const fresh =
    lastResult !== null &&
    selected !== null &&
    (lastResult.groupId === null || selected.groupId === lastResult.groupId);
  const [focusedGroup, setFocusedGroup] = useState<string | null>(null);
  useEffect(() => {
    if (fresh && selected) setFocusedGroup(selected.groupId);
  }, [fresh, selected]);
  const announcement = lastResult ? separateAnnouncement(lastResult.stems) : "";

  const pinGroup = (group: SeparationGroup, pinned: boolean) => {
    for (const clip of group.stems) void handleTogglePin(clip.id, pinned);
  };
  const archiveGroup = async (group: SeparationGroup) => {
    const [last, ...rest] = [...group.stems].reverse();
    try {
      await Promise.all(
        rest.map((clip) => setAudioClipFlags(clip.id, { archived: true })),
      );
    } catch (error) {
      toast.error(
        error instanceof Error ? error.message : "Could not archive the stems.",
      );
      return;
    }
    if (last) await handleArchiveClip(last.id);
  };
  const deleteGroup = async (group: SeparationGroup) => {
    // A clip saved without a run is a group of one.
    const groupId = group.stems[0]?.group_id;
    if (!groupId) {
      for (const clip of group.stems) await handleDeleteClip(clip.id);
      return;
    }
    await handleDeleteGroup(
      groupId,
      group.stems.map((clip) => clip.id),
    );
  };

  // The selected run leaves the list, so its menu moves onto the stem mixer.
  const groupMenu = (group: SeparationGroup, variant: "row" | "toolbar") => (
    <GalleryItemMenu
      variant={variant}
      className={
        variant === "toolbar"
          ? "size-[calc(32px*var(--ui-space-scale,1))] shrink-0 text-muted-foreground hover:text-foreground"
          : undefined
      }
      noun="clip"
      leadingItems={
        <DropdownMenuSub>
          <DropdownMenuSubTrigger>
            <HugeiconsIcon icon={FloppyDiskIcon} strokeWidth={1.75} className="size-icon" />
            Save as voice…
          </DropdownMenuSubTrigger>
          <DropdownMenuSubContent>
            {group.stems.map((clip) => (
              <DropdownMenuItem
                key={clip.id}
                onSelect={() =>
                  onSendStem(STEM_SAVE_VOICE_TARGET, clip, stemSendName(group.title, clip.role))
                }
              >
                {stemLabel(clip.role ?? "")}
              </DropdownMenuItem>
            ))}
          </DropdownMenuSubContent>
        </DropdownMenuSub>
      }
      active={active}
      pinned={group.pinned}
      archived={false}
      onTogglePin={() => pinGroup(group, !group.pinned)}
      onToggleArchive={() => void archiveGroup(group)}
      onDelete={() => void deleteGroup(group)}
      onDownload={() => void downloadGroup(group)}
      onAddToProject={async (projectId) => {
        let already = true;
        for (const clip of group.stems) {
          const result = await addAudioClipToProject(
            clip.id,
            projectId,
          );
          already = already && result.already;
        }
        return { already };
      }}
    />
  );
  return (
    <>
      <output aria-live="polite" aria-atomic="true" className="sr-only">
        {announcement}
      </output>
      <ClipsCard
        label={groups.length > 0 ? "Separations" : "Separate audio"}
        title="Separations"
        bare={groups.length === 0 && !pendingRun && !selected && !fallbackClip}
        count={groups.length}
        countMore={hasMore}
        action={
          groups.length > 0 ? (
            <ClipsDeleteAll noun="separations" active={active} onConfirm={handleClearGallery} />
          ) : null
        }
      >
        {pendingRun ? (
          <output className={cn(CLIPS_TOP_ROW, "flex items-center gap-3")}>
            <span
              className={cn(
                "grid shrink-0 place-items-center rounded-full bg-wash-6 text-muted-foreground",
                CLIP_ICON_COLUMN,
              )}
            >
              <Spinner className="size-4" />
            </span>
            <span className="grid min-w-0 flex-1 gap-0.5">
              <span className="truncate text-ui-15 font-medium leading-snug text-foreground">
                {pendingRun.title}
              </span>
              <span className="text-ui-12 text-muted-foreground">
                {pendingRun.model
                  ? `${separateVerb(pendingRun.goal)} with ${audioModelLabel(pendingRun.model)}…`
                  : `${separateVerb(pendingRun.goal)}…`}{" "}
                The result appears here when it is ready.
              </span>
            </span>
          </output>
        ) : selected ? (
          <div className="w-full">
            <SelectedSeparation
              key={selected.groupId}
              group={selected}
              autoFocus={focusedGroup === selected.groupId}
              active={active}
              actions={groupMenu(selected, "toolbar")}
              onSendStem={(target, clip, name) => {
                clearLastResult();
                onSendStem(target, clip, name);
              }}
            />
            {selected.complete ? null : (
              <p className={cn("mt-2 text-ui-12 text-muted-foreground", CLIPS_TITLE_INSET)}>
                {selected.stems.length} of {selected.expectedStems} stems; the
                others were deleted.
              </p>
            )}
          </div>
        ) : fallbackClip ? (
          <ClipsCardEmpty
            text="Stems saved, waiting for the history to list them."
            actions={
              <div>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={handleDownloadFallbackClip}
                >
                  <HugeiconsIcon icon={Download01Icon} className="size-3.5" />
                  Download the first stem
                </Button>
              </div>
            }
          />
        ) : (
          <ClipsCardEmpty
            icon={audioWorkflowTab("separate").icon}
            title={separateEmptyTitle(separate.goal)}
            text={
              modelReady
                ? "Add a recording and press Generate."
                : "Load a model, add a recording, and press Generate."
            }
            actions={
              modelReady ? null : (
                <RecommendedModelPicks models={recommendedModels} onPick={onPickModel} />
              )
            }
          />
        )}
        {/* The selected run is the top row, so the list leaves it out. */}
        {groups.some((group) => group.groupId !== selected?.groupId) ? (
          <div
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
            {groups
              .filter((group) => group.groupId !== selected?.groupId)
              .map((group) => {
              return (
                // Shell, not a button: the pin badge and dots menu are buttons and cannot nest.
                <div
                  key={group.groupId}
                  className={CLIP_ROW}
                >
                  <span
                    aria-hidden="true"
                    className={CLIP_ROW_TILE}
                  >
                    <HugeiconsIcon icon={AiSpeechIcon} strokeWidth={1.75} className={CLIP_ROW_ICON} />
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      const first = group.stems[0];
                      if (first) selectClip(first.id);
                    }}
                    className={CLIP_ROW_SELECT}
                  >
                    <span className="grid min-w-0 flex-1 gap-0.5">
                      <span className="truncate text-ui-13" title={group.title}>
                        {group.title}
                      </span>
                      <GalleryItemMetadata
                        layout="inline"
                        model={group.model}
                        modelLabel={audioModelLabel(group.model)}
                        createdAt={group.createdAt}
                        suffix={separationGroupSummary(group)}
                        visible={showGalleryMetadata}
                      />
                    </span>
                    <span className={CLIP_ROW_DURATION}>
                      {formatClipDuration(group.durationS)}
                    </span>
                  </button>
                  {group.pinned && (
                    <GalleryPinBadge
                      noun="clip"
                      className={CLIP_ROW_PIN}
                      onUnpin={() => pinGroup(group, false)}
                    />
                  )}
                  <span className={CLIP_ROW_MENU}>{groupMenu(group, "row")}</span>
                </div>
              );
            })}
          </div>
        ) : null}
      </ClipsCard>
    </>
  );
}
