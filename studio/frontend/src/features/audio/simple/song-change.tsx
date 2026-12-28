// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type Ref, useEffect, useState } from "react";

import { PanelSlider } from "@/features/create";
import type { AudioGalleryClip } from "../api";
import type { AudioSourceStatus } from "../hooks/audio-source-state";
import {
  EXTEND_MAX_S,
  EXTEND_MIN_S,
  MUSIC_EDIT_ACTION_HINT,
  MUSIC_EDIT_ACTION_LABEL,
  MUSIC_EDIT_DEFAULT_STRENGTH,
  actionFor,
  editActions,
  editBeyondEndS,
  editMaxRanges,
  editRangeProblem,
  editSourceTooLong,
  editUsesRanges,
  editUsesStrength,
  formatEditLimit,
} from "../music/music-edit-rules";
import type {
  MusicEditAction,
  MusicEditDraft,
  MusicModeRule,
} from "../music/music-types";
import { WriteField } from "./box";
import { Pick } from "./look";
import { PartsPick } from "./parts-pick";
import { SourceBox } from "./source-box";
import type { AudioSourceInputHandle } from "./source-context";

const ANY_LENGTH_S = 600;

export function SongChange({
  rule,
  draft,
  onChange,
  onStatus,
  handle,
  clips,
  active,
}: {
  rule: MusicModeRule;
  draft: MusicEditDraft;
  onChange: (patch: Partial<MusicEditDraft>) => void;
  onStatus: (status: AudioSourceStatus) => void;
  handle: Ref<AudioSourceInputHandle>;
  clips: readonly AudioGalleryClip[];
  active: boolean;
}) {
  const actions = editActions(rule);
  const action: MusicEditAction | null =
    draft.action && actions.includes(draft.action) ? draft.action : null;
  const { source } = draft;
  const length = source?.durationS ?? null;
  const [adding, setAdding] = useState<number | null>(null);
  // One is always chosen: the same change by another name, or else the first.
  const next = actionFor(actions, draft.action) ?? actions[0] ?? null;
  useEffect(() => {
    if (action === null && next !== null) onChange({ action: next });
  }, [action, next, onChange]);
  const parts = editUsesRanges(action);
  const strength = action ? MUSIC_EDIT_DEFAULT_STRENGTH[action] : undefined;
  const tooLong = editSourceTooLong(rule, length);
  const problem =
    source && !tooLong && draft.ranges.length > 0
      ? editRangeProblem(rule, { action, ranges: draft.ranges }, length)
      : null;
  return (
    <>
      <SourceBox
        inRow={true}
        ask={{
          box: "song",
          title: "Drop a song here",
          line: rule.max_source_s
            ? `Up to ${formatEditLimit(rule.max_source_s)}.`
            : "Any length you like.",
          file: "Choose a song",
          first: "file",
        }}
        value={source}
        onChange={(next) =>
          onChange({
            source: next,
            ranges: next && next.id === source?.id ? draft.ranges : [],
          })
        }
        onStatus={onStatus}
        handle={handle}
        clips={clips}
        active={active}
        seconds={rule.max_source_s ?? ANY_LENGTH_S}
        problem={tooLong}
        wave={!parts && action !== "extend"}
      />
      {source && !tooLong && (
        <>
          {actions.length > 1 && (
            <div
              role="group"
              aria-label="What to do with it"
              className="flex flex-wrap gap-1.5"
            >
              {actions.map((one) => (
                <Pick
                  key={one}
                  on={action === one}
                  onClick={() =>
                    onChange({
                      action: one,
                      ranges: draft.ranges.slice(0, editMaxRanges(rule, one)),
                    })
                  }
                >
                  {MUSIC_EDIT_ACTION_LABEL[one]}
                </Pick>
              ))}
            </div>
          )}
          {action && (
            <p className="-mt-0.5 px-1.5 text-pretty text-ui-13 text-muted-foreground">
              {MUSIC_EDIT_ACTION_HINT[action]}
            </p>
          )}
          {(parts || action === "extend") && (
            <PartsPick
              source={source}
              parts={parts ? draft.ranges : []}
              most={editMaxRanges(rule, action)}
              tail={
                action === "extend"
                  ? (adding ?? draft.extendS)
                  : editBeyondEndS(action)
              }
              grows={action === "extend"}
              problem={problem}
              onChange={(ranges) => onChange({ ranges })}
            />
          )}
          {(editUsesStrength(action) || action === "extend") && (
            <div className="rounded-[20px] bg-wash-4 p-4">
              {action === "extend" ? (
                <PanelSlider
                  label="Seconds to add"
                  value={Math.min(
                    EXTEND_MAX_S,
                    Math.max(EXTEND_MIN_S, draft.extendS),
                  )}
                  min={EXTEND_MIN_S}
                  max={EXTEND_MAX_S}
                  step={1}
                  onDraft={setAdding}
                  onChange={(extendS) => onChange({ extendS })}
                />
              ) : (
                <PanelSlider
                  label="How much to change"
                  hint="Lower keeps more of the song as it is."
                  value={draft.strength ?? strength ?? 0.5}
                  min={0}
                  max={1}
                  step={0.05}
                  initial={strength}
                  onChange={(next) => onChange({ strength: next })}
                />
              )}
            </div>
          )}
          {action && (
            <WriteField
              id="music-edit-prompt"
              label={
                editUsesStrength(action)
                  ? "What it should sound like"
                  : "What the new part should sound like"
              }
              value={draft.prompt}
              onChange={(prompt) => onChange({ prompt })}
              rows={2}
              placeholder={
                editUsesStrength(action)
                  ? "Describe how it should sound now"
                  : "Describe what you want to hear there"
              }
            />
          )}
        </>
      )}
    </>
  );
}
