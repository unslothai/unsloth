// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  sandboxFileForSrc,
  sandboxFilePath,
} from "../../../components/assistant-ui/sandbox-files.ts";
import type { ChatFile } from "./chat-files.ts";

const INLINE_RASTER = /^data:image\/(?:avif|bmp|gif|jpe?g|png|webp)[;,]/i;

export function chatFilePreviewSource(file: ChatFile): string | null {
  if (file.kind !== "image") return null;
  if (file.sandbox) {
    const path = sandboxFilePath(file.sandbox.sessionId, file.sandbox.name);
    return sandboxFileForSrc(path) !== null ? path : null;
  }
  return file.dataUrl && INLINE_RASTER.test(file.dataUrl) ? file.dataUrl : null;
}
