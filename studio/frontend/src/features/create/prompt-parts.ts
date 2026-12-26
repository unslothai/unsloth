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

export type IdeaKind = "image" | "video" | "edit";

export interface PromptPart {
  label: string;
  words: string;
  /** Column and row of its picture in idea-tiles.webp. */
  tile: readonly [number, number];
  move?: string;
  icon?: IconSvgElement;
  tint?: string;
}

export interface PartGroup {
  label: string;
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

export const shuffleParts = (
  prompt: string,
  groups: readonly PartGroup[],
  random: () => number = Math.random,
): string =>
  groups.reduce((text, group) => {
    const fresh = group.parts.filter((part) => !hasPart(text, part));
    return togglePart(text, fresh[Math.floor(random() * fresh.length)], group);
  }, prompt);

const WHO = [
  "a red fox in a yellow raincoat",
  "an old astronaut",
  "a tiny robot",
  "a corgi in round glasses",
  "a family of ducks",
  "a knight in shining armor",
  "a sleepy bear",
  "a cat in a bow tie",
  "a gentle giant made of moss",
  "a penguin in a red scarf",
  "a pair of otters",
  "a grandmother in neon sneakers",
  "a small green dragon",
  "a cheerful snowman",
  "a raccoon in a chef's hat",
  "a hedgehog with a backpack",
  "a marble statue",
  "a friendly ghost",
  "a llama in a knitted sweater",
  "a baby elephant",
];
const DOING = [
  "running a noodle stand on a rainy street",
  "riding a paper boat down a mountain stream",
  "playing a grand piano on a frozen lake",
  "having tea on top of a cloud",
  "fishing for stars from a crescent moon",
  "driving a tiny red car along the coast",
  "reading in a library overgrown with ferns",
  "watching fireworks from a rooftop",
  "baking bread in a cozy treehouse",
  "painting a sunset on a cliff by the sea",
  "waiting for a train in a field of sunflowers",
  "dancing in a flooded ballroom",
  "flying a kite in the desert",
  "napping in a giant teacup",
  "exploring a cave full of glowing mushrooms",
  "surfing a wave of autumn leaves",
  "watering plants on a rooftop above a busy city",
  "floating past the window of a space station",
  "carrying a lantern through a snowy forest",
  "opening a door in the middle of the ocean",
];
/** Any of the one can be doing any of the other. */
export const SUBJECTS: readonly string[] = WHO.flatMap((who) =>
  DOING.map((doing) => `${who[0].toUpperCase()}${who.slice(1)} ${doing}`),
);
// A scene like these needs room around it.
const TOO_CLOSE = "extreme close-up";

const withoutParts = (prompt: string, groups: readonly PartGroup[]) =>
  groups
    .flatMap(({ parts }) => parts)
    .reduce(withoutPart, prompt)
    .trim();

/** Nothing here is the user's own: empty, only looks, or an earlier surprise. */
export function madeUp(prompt: string, groups: readonly PartGroup[]): boolean {
  const bare = withoutParts(prompt, groups);
  return bare === "" || SUBJECTS.includes(bare);
}

export function surprise(
  prompt: string,
  groups: readonly PartGroup[],
  random: () => number = Math.random,
): string {
  const last = withoutParts(prompt, groups);
  const fresh = SUBJECTS.filter((subject) => subject !== last);
  const roomy = groups.map((group) => ({
    ...group,
    parts: group.parts.filter(({ words }) => words !== TOO_CLOSE),
  }));
  return shuffleParts(
    fresh[Math.floor(random() * fresh.length)],
    roomy,
    random,
  );
}

/** Fields in braces are filled in, not described: loose words would break them. */
export const takesParts = (prompt: string): boolean =>
  !prompt.trimStart().startsWith("{");
