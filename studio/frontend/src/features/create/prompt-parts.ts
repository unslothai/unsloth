// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ArrowRight02Icon,
  ArrowUp02Icon,
  DroneIcon,
  Orbit01Icon,
  SquareLock01Icon,
  WavingHand01Icon,
  ArrowExpand01Icon,
  ArrowShrink01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

/** What the prompt is for: a picture, a clip, or a change to a picture. */
export type IdeaKind = "image" | "video" | "edit";

export interface PromptPart {
  label: string;
  /** The words it puts in the prompt. */
  words: string;
  /** Column and row of its picture in idea-tiles.webp. */
  tile: readonly [number, number];
  /** How the picture moves, for a camera, and its sign for when nothing may. */
  move?: string;
  icon?: IconSvgElement;
  /** Recolours the picture, for a change of colour. */
  tint?: string;
}

export interface PartGroup {
  label: string;
  /** Changes go together; a look or a light replaces the one before. */
  many?: boolean;
  parts: readonly PromptPart[];
}

const LOOK: PartGroup = {
  label: "Look",
  parts: [
    { label: "Photo", words: "natural 35mm photograph", tile: [0, 0] },
    { label: "Film still", words: "cinematic film still", tile: [1, 0] },
    { label: "Illustration", words: "flat vector illustration", tile: [2, 0] },
    { label: "Watercolor", words: "loose watercolor painting", tile: [3, 0] },
    { label: "Ink", words: "black ink drawing", tile: [4, 0] },
    { label: "Anime", words: "hand-drawn anime", tile: [5, 0] },
    { label: "3D", words: "soft 3D render", tile: [6, 0] },
    { label: "Pixel art", words: "detailed pixel art", tile: [7, 0] },
  ],
};
const LIGHT: PartGroup = {
  label: "Light",
  parts: [
    { label: "Golden hour", words: "warm golden hour light", tile: [0, 1] },
    { label: "Soft", words: "soft window light", tile: [1, 1] },
    { label: "Dramatic", words: "dramatic side light", tile: [2, 1] },
    { label: "Misty", words: "morning mist", tile: [3, 1] },
    { label: "Neon", words: "neon glow", tile: [4, 1] },
    { label: "Night", words: "street lamps at night", tile: [5, 1] },
    { label: "Candles", words: "warm candlelight", tile: [6, 1] },
    { label: "Backlit", words: "backlit with a glowing rim", tile: [7, 1] },
  ],
};
const VIEW: PartGroup = {
  label: "View",
  parts: [
    { label: "Close up", words: "extreme close-up", tile: [0, 2] },
    { label: "Wide", words: "wide establishing shot", tile: [1, 2] },
    { label: "From above", words: "seen from directly above", tile: [2, 2] },
    { label: "Low angle", words: "low angle view", tile: [3, 2] },
    { label: "Blur", words: "shallow depth of field", tile: [4, 2] },
    { label: "Symmetry", words: "symmetrical framing", tile: [5, 2] },
    { label: "Side on", words: "side profile view", tile: [6, 2] },
    { label: "From behind", words: "seen from behind", tile: [7, 2] },
  ],
};
const CAMERA: PartGroup = {
  label: "Camera",
  parts: [
    {
      label: "Still",
      words: "locked-off static camera",
      tile: [3, 3],
      move: "still",
      icon: SquareLock01Icon,
    },
    {
      label: "Push in",
      words: "camera slowly pushes in",
      tile: [3, 3],
      move: "push",
      icon: ArrowExpand01Icon,
    },
    {
      label: "Pull back",
      words: "camera slowly pulls back",
      tile: [3, 3],
      move: "pull",
      icon: ArrowShrink01Icon,
    },
    {
      label: "Pan",
      words: "slow camera pan",
      tile: [3, 3],
      move: "pan",
      icon: ArrowRight02Icon,
    },
    {
      label: "Orbit",
      words: "camera orbits the subject",
      tile: [3, 3],
      move: "orbit",
      icon: Orbit01Icon,
    },
    {
      label: "Handheld",
      words: "handheld camera",
      tile: [3, 3],
      move: "handheld",
      icon: WavingHand01Icon,
    },
    {
      label: "Drone",
      words: "aerial drone shot rising",
      tile: [3, 3],
      move: "drone",
      icon: DroneIcon,
    },
    {
      label: "Tilt up",
      words: "camera slowly tilts up",
      tile: [3, 3],
      move: "tilt",
      icon: ArrowUp02Icon,
    },
  ],
};
/** Edit has these alone; Create leads to them. */
export const CHANGES: PartGroup = {
  label: "Changes",
  many: true,
  parts: [
    { label: "No background", words: "Remove the background", tile: [0, 3] },
    { label: "Night", words: "Make it night", tile: [2, 3] },
    { label: "Snow", words: "Make it snow", tile: [1, 3] },
    { label: "Golden hour", words: "Make it golden hour", tile: [0, 1] },
    {
      label: "Warmer",
      words: "Make the colors warmer",
      tile: [0, 0],
      tint: "sepia(0.45) saturate(1.5)",
    },
    {
      label: "Black and white",
      words: "Make it black and white",
      tile: [0, 0],
      tint: "grayscale(1)",
    },
    { label: "Watercolor", words: "Turn it into a watercolor", tile: [3, 0] },
    { label: "Sketch", words: "Turn it into an ink sketch", tile: [4, 0] },
  ],
};

export const PART_GROUPS: Record<IdeaKind, readonly PartGroup[]> = {
  image: [LOOK, LIGHT, VIEW],
  video: [CAMERA, LOOK, LIGHT],
  edit: [CHANGES],
};

const JOIN = /[\s,.;]+$/;
const escaped = (words: string) => words.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const wordsIn = (words: string) =>
  new RegExp(`(^|[,.;\\n]\\s*)${escaped(words)}(?=\\s*(?:[,.;\\n]|$))`, "i");

export const hasPart = (prompt: string, { words }: PromptPart): boolean =>
  wordsIn(words).test(prompt);

function withoutPart(prompt: string, { words }: PromptPart): string {
  const found = wordsIn(words).exec(prompt);
  if (!found) return prompt;
  const before = prompt.slice(0, found.index);
  const after = prompt.slice(found.index + found[0].length);
  // The first part takes the comma after it along, a later one the comma before it.
  return before.trim() ? before + after : after.replace(/^[\s,.;]+/, "");
}

/** Adds the part's words to the end of the prompt, or takes them out again. */
export function togglePart(
  prompt: string,
  part: PromptPart,
  group: PartGroup,
): string {
  if (hasPart(prompt, part)) return withoutPart(prompt, part);
  const kept = group.many ? prompt : group.parts.reduce(withoutPart, prompt);
  const start = kept.replace(JOIN, "");
  if (!start) return part.words;
  return `${start}${group.many ? ". " : ", "}${part.words}`;
}

/** One part from every group, each different from what is there. */
export const shuffleParts = (
  prompt: string,
  groups: readonly PartGroup[],
  random: () => number = Math.random,
): string =>
  groups.reduce((text, group) => {
    const fresh = group.parts.filter((part) => !hasPart(text, part));
    return togglePart(text, fresh[Math.floor(random() * fresh.length)], group);
  }, prompt);

/** Fields in braces are filled in, not described: loose words would break them. */
export const takesParts = (prompt: string): boolean =>
  !prompt.trimStart().startsWith("{");
