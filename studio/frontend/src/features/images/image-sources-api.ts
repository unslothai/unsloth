// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Kept out of api.ts, which the eager chat chunk carries: only the Images page calls these.
import { authFetch } from "@/features/auth";
import { MAX_UPLOAD_IMAGE_SIDE, blobToDataUrl, fitImageDataUrl } from "@/lib/image-fit";

import { fetchGalleryBlob, type GalleryImage, parseJson } from "./api";
import type { RestoreSlots } from "./lib/edit-history";

export function imageSourceUrl(id: string, slot: string): string {
  return `/api/inference/images/gallery/${id}/source/${slot}`;
}

export async function listImageVersions(id: string, signal?: AbortSignal): Promise<GalleryImage[]> {
  const data = await parseJson<{ images: GalleryImage[] }>(
    await authFetch(`/api/inference/images/gallery/${id}/versions`, { signal }),
  );
  return data.images ?? [];
}

// A gallery source is the original file, which can be larger than what an edit takes.
const read = async (id: string, slot: string) =>
  fitImageDataUrl(await blobToDataUrl(await fetchGalleryBlob(imageSourceUrl(id, slot))), MAX_UPLOAD_IMAGE_SIDE);

export async function readImageSources(
  id: string,
  slots: RestoreSlots,
): Promise<{ init: string | null; mask: string | null; marks: string | null; references: string[] }> {
  const [init, mask, marks, ...references] = await Promise.all([
    slots.init ? read(id, slots.init) : null,
    slots.mask ? read(id, slots.mask) : null,
    slots.marks ? read(id, slots.marks) : null,
    ...slots.references.map((slot) => read(id, slot)),
  ]);
  return { init, mask, marks, references: references.filter((r): r is string => r !== null) };
}
