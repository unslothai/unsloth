// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ggufQuantLabel } from "@/features/model-picker/model-config/model-identity";
import type { LoadedMedia } from "./loaded-media-name";

/** Which quant row of the model list is the loaded one; undefined while nothing is loaded. */
export function loadedMediaVariant(
  status: LoadedMedia | null | undefined,
): string | null | undefined {
  if (!status?.loaded) return undefined;
  const file = status.gguf_filename;
  if (status.gguf_variant) return status.gguf_variant;
  return file && /\.gguf$/i.test(file) ? ggufQuantLabel(file) : null;
}
