// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DiffusionGenerateRequest, GalleryImage } from "../api";

type Sourced = Pick<GalleryImage, "id" | "sources">;

export interface RestoreSlots {
  init: string | null;
  mask: string | null;
  marks: string | null;
  references: string[];
}

export function restorableSlots(image: Sourced): RestoreSlots | null {
  const { sources } = image;
  if (!sources?.init) return null;
  return {
    init: "init",
    mask: sources.mask ? "mask" : null,
    marks: sources.marks || sources.viewer_marked ? "marks" : null,
    references: (sources.references ?? []).map((_, i) => `references-${i}`),
  };
}

// Pins are part of the picture, so without the closing paragraph about them the model draws them too.
export function explainedEdit<T extends { instruction: string }>(edit: T | null, prompt: string): T | null {
  const explanation = edit?.instruction.split("\n\n").at(-1) ?? "";
  return edit && prompt.includes(explanation) ? edit : null;
}

// A localized layer takes the marks slot, so the picture with its pins is kept as the source instead.
export function viewerReplayFields(
  edit: { original: string; instruction: string; title: string },
  prompt: string,
  galleryId: string | null,
  localized: boolean,
): Pick<DiffusionGenerateRequest, "source_image_id" | "viewer_marked" | "source_image" | "saved_prompt"> {
  if (localized) return { source_image_id: undefined };
  return {
    viewer_marked: true,
    source_image: galleryId ? undefined : edit.original,
    saved_prompt: prompt.trim() === edit.instruction ? edit.title : undefined,
  };
}
