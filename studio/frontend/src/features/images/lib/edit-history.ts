// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { GalleryImage } from "../api";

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
