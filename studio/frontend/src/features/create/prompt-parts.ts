// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Camera01Icon,
  ColorsIcon,
  MagicWand01Icon,
  Sun01Icon,
} from "@hugeicons/core-free-icons";
import type { IconSvgElement } from "@hugeicons/react";

/** What the prompt is for: a picture, a clip, or a change to a picture. */
export type IdeaKind = "image" | "video" | "edit";

interface PromptPart {
  label: string;
  /** The words it puts in the prompt. */
  words: string;
}

export interface PartGroup {
  label: string;
  icon: IconSvgElement;
  /** Changes go together; a look or a light replaces the one before. */
  many?: boolean;
  parts: readonly PromptPart[];
}

const LOOK: PartGroup = {
  label: "Look",
  icon: ColorsIcon,
  parts: [
    { label: "Photo", words: "natural 35mm photograph" },
    { label: "Film still", words: "cinematic film still" },
    { label: "Illustration", words: "flat vector illustration" },
    { label: "Watercolor", words: "loose watercolor painting" },
    { label: "Ink", words: "black ink drawing" },
    { label: "Anime", words: "hand-drawn anime" },
    { label: "3D", words: "soft 3D render" },
    { label: "Pixel art", words: "detailed pixel art" },
  ],
};
const LIGHT: PartGroup = {
  label: "Light",
  icon: Sun01Icon,
  parts: [
    { label: "Golden hour", words: "warm golden hour light" },
    { label: "Soft", words: "soft window light" },
    { label: "Dramatic", words: "dramatic side light" },
    { label: "Misty", words: "morning mist" },
    { label: "Neon", words: "neon glow" },
    { label: "Night", words: "street lamps at night" },
  ],
};

export const PART_GROUPS: Record<IdeaKind, readonly PartGroup[]> = {
  image: [
    LOOK,
    LIGHT,
    {
      label: "View",
      icon: Camera01Icon,
      parts: [
        { label: "Close up", words: "close-up" },
        { label: "Wide", words: "wide establishing shot" },
        { label: "From above", words: "seen from above" },
        { label: "Low angle", words: "low angle view" },
        { label: "Blurred background", words: "shallow depth of field" },
        { label: "Symmetrical", words: "symmetrical framing" },
      ],
    },
  ],
  video: [
    {
      label: "Camera",
      icon: Camera01Icon,
      parts: [
        { label: "Still", words: "locked-off static camera" },
        { label: "Push in", words: "camera slowly pushes in" },
        { label: "Pull back", words: "camera slowly pulls back" },
        { label: "Pan", words: "slow camera pan" },
        { label: "Orbit", words: "camera orbits the subject" },
        { label: "Handheld", words: "handheld camera" },
        { label: "Drone", words: "aerial drone shot" },
      ],
    },
    LOOK,
    LIGHT,
  ],
  edit: [
    {
      label: "Common changes",
      icon: MagicWand01Icon,
      many: true,
      parts: [
        { label: "Remove the background", words: "Remove the background" },
        { label: "Remove the people", words: "Remove the people" },
        { label: "Make it night", words: "Make it night" },
        { label: "Make it snow", words: "Make it snow" },
        { label: "Warmer colors", words: "Make the colors warmer" },
        { label: "Black and white", words: "Make it black and white" },
        { label: "Turn into a watercolor", words: "Turn it into a watercolor" },
        { label: "Turn into a sketch", words: "Turn it into a pencil sketch" },
      ],
    },
  ],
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

/** Fields in braces are filled in, not described: loose words would break them. */
export const takesParts = (prompt: string): boolean =>
  !prompt.trimStart().startsWith("{");
