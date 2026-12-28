// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { MIN_RANGE_S } from "../components/waveform-range";
import type {
  MusicEditAction,
  MusicEditDraft,
  MusicModeRule,
} from "./music-types";

export const MUSIC_EDIT_ACTION_LABEL: Record<MusicEditAction, string> = {
  repaint: "Redo a part",
  extend: "Make it longer",
  cover: "Same tune, new style",
  continue: "Add instruments",
  inpaint: "Redo some parts",
  restyle: "New style",
};

export const MUSIC_EDIT_ACTION_HINT: Record<MusicEditAction, string> = {
  repaint:
    "The part you pick is made again, and the rest stays. It can run past the end.",
  extend: "It goes on after the end.",
  cover: "The melody and the words stay. The sound around them changes.",
  continue: "New parts play along with the whole song.",
  inpaint: "The parts you pick are made again, and the rest stays.",
  restyle: "The whole song again, in another style.",
};

export const REPAINT_BEYOND_END_S = 30;

export const EXTEND_MIN_S = 5;
export const EXTEND_MAX_S = 120;

export const MUSIC_EDIT_DEFAULT_STRENGTH: Partial<
  Record<MusicEditAction, number>
> = {
  cover: 0.5,
  restyle: 0.45,
};

export function editUsesRanges(action: MusicEditAction | null): boolean {
  return action === "repaint" || action === "inpaint";
}

export function editUsesStrength(action: MusicEditAction | null): boolean {
  return action === "cover" || action === "restyle";
}

/** Each family has its own word for the same change. */
const TWIN: Partial<Record<MusicEditAction, MusicEditAction>> = {
  repaint: "inpaint",
  inpaint: "repaint",
  cover: "restyle",
  restyle: "cover",
};

/** What was asked for, as a model with these actions calls it; null when it cannot. */
export function actionFor(
  actions: readonly MusicEditAction[],
  wanted: MusicEditAction | null,
): MusicEditAction | null {
  if (wanted === null) return actions[0] ?? null;
  const twin = TWIN[wanted];
  return actions.includes(wanted)
    ? wanted
    : twin && actions.includes(twin)
      ? twin
      : null;
}

type SongToChange = Pick<MusicEditDraft, "action" | "source">;

/** Whether a model does what was asked, to a song of this length. */
export const canChange = (rule: MusicModeRule, draft: SongToChange): boolean =>
  actionFor(rule.actions ?? [], draft.action) !== null &&
  editSourceTooLong(rule, draft.source?.durationS ?? null) === null;

const EDITORS: readonly [RegExp, MusicModeRule][] = [
  [
    /ACE-Step/i,
    { id: "edit", actions: ["repaint", "extend", "cover"], max_source_s: 600 },
  ],
  [
    /Stable-Audio-3-Medium/i,
    { id: "edit", actions: ["inpaint", "restyle"], max_source_s: 380 },
  ],
  [
    /Stable-Audio-3-Small-Music/i,
    { id: "edit", actions: ["inpaint", "restyle"], max_source_s: 120 },
  ],
];

/** The same from a model's name alone, before it is open. */
export const nameChanges = (id: string, draft: SongToChange): boolean =>
  EDITORS.some(([name, rule]) => name.test(id) && canChange(rule, draft));

export function editMaxRanges(
  rule: MusicModeRule,
  action: MusicEditAction | null,
): number {
  if (action === "repaint") return 1;
  if (action === "inpaint") return Math.max(1, rule.max_ranges ?? 1);
  return 0;
}

export function editBeyondEndS(action: MusicEditAction | null): number {
  return action === "repaint" ? REPAINT_BEYOND_END_S : 0;
}

export function editActions(rule: MusicModeRule): MusicEditAction[] {
  return rule.actions ?? [];
}

export function formatEditLimit(seconds: number): string {
  if (seconds >= 60 && seconds % 60 === 0) {
    const minutes = seconds / 60;
    return `${minutes} ${minutes === 1 ? "minute" : "minutes"}`;
  }
  if (seconds > 120)
    return `${Math.floor(seconds / 60)} min ${Math.round(seconds % 60)} s`;
  return `${Math.round(seconds)} s`;
}

export function editSourceTooLong(
  rule: MusicModeRule,
  sourceDurationS: number | null,
): string | null {
  if (rule.max_source_s === undefined || sourceDurationS === null) return null;
  return sourceDurationS > rule.max_source_s
    ? `This song is too long. Up to ${formatEditLimit(rule.max_source_s)} works. Trim it first.`
    : null;
}

// Times come back rounded to a hundredth; allow that much slack.
const EPSILON = 0.011;

export function editRangeProblem(
  rule: MusicModeRule,
  draft: Pick<MusicEditDraft, "action" | "ranges">,
  sourceDurationS: number | null,
): string | null {
  const { action, ranges } = draft;
  if (!editUsesRanges(action)) return null;
  if (ranges.length === 0) {
    return action === "inpaint"
      ? "Select the parts to change on the waveform."
      : "Select the part to change on the waveform.";
  }
  const max = editMaxRanges(rule, action);
  if (ranges.length > max) {
    return max === 1
      ? "Select one part to change."
      : `Select up to ${max} parts.`;
  }
  for (const range of ranges) {
    if (
      !(Number.isFinite(range.start_s) && Number.isFinite(range.end_s)) ||
      range.start_s < 0 ||
      range.end_s - range.start_s < MIN_RANGE_S - EPSILON
    ) {
      return `Make each selected part at least ${MIN_RANGE_S} s long.`;
    }
    if (sourceDurationS === null) continue;
    if (range.start_s >= sourceDurationS) {
      return "A selected part starts after the clip ends. Move it inside the clip.";
    }
    if (range.end_s > sourceDurationS + editBeyondEndS(action) + EPSILON) {
      return action === "repaint"
        ? `The new part can run at most ${REPAINT_BEYOND_END_S} seconds past the end.`
        : "A selected part runs past the end of the clip.";
    }
  }
  return null;
}

export function musicEditProblem(
  rule: MusicModeRule,
  draft: MusicEditDraft,
  sourceDurationS: number | null,
): string | null {
  if (!draft.source) return "Pick a clip to edit.";
  const actions = editActions(rule);
  if (actions.length === 0) return "This model cannot edit clips.";
  if (!(draft.action && actions.includes(draft.action))) {
    return "Pick what to do with the clip.";
  }
  const tooLong = editSourceTooLong(rule, sourceDurationS);
  if (tooLong) return tooLong;
  const rangeProblem = editRangeProblem(rule, draft, sourceDurationS);
  if (rangeProblem) return rangeProblem;
  if (
    draft.action === "extend" &&
    !(draft.extendS >= EXTEND_MIN_S && draft.extendS <= EXTEND_MAX_S)
  ) {
    return `Add between ${EXTEND_MIN_S} and ${EXTEND_MAX_S} seconds.`;
  }
  if (!draft.prompt.trim()) {
    return editUsesStrength(draft.action)
      ? "Describe the new style."
      : "Describe what the new part should sound like.";
  }
  return null;
}

export type SendAction = "edit" | "extend";

export function sendActionsFor(
  editActions: readonly string[],
): readonly SendAction[] {
  if (editActions.length === 0) return [];
  return editActions.includes("extend") ? ["edit", "extend"] : ["edit"];
}
