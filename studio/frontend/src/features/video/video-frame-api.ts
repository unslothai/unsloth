// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { blobToDataUrl } from "@/lib/image-fit";

export async function galleryVideoFrame(id: string, at: "first" | "last"): Promise<string> {
  const response = await authFetch(`/api/inference/video/gallery/${encodeURIComponent(id)}/frame?at=${at}`);
  if (!response.ok) throw new Error(await readFastApiError(response));
  return blobToDataUrl(await response.blob());
}
