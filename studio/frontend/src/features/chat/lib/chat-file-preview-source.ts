// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  sandboxFileForSrc,
  sandboxFilePath,
} from "../../../components/assistant-ui/sandbox-files.ts";
import type { ChatFile } from "./chat-files.ts";

const INLINE_RASTER = /^data:image\/(?:avif|bmp|gif|jpe?g|png|webp)[;,]/i;

function isHexDigit(code: number): boolean {
  return (
    (code >= 48 && code <= 57) ||
    (code >= 65 && code <= 70) ||
    (code >= 97 && code <= 102)
  );
}

export function inlineImageExceedsLimit(
  url: string,
  maxBytes: number,
): boolean {
  const comma = url.indexOf(",");
  const start = comma + 1;
  const length = url.length - start;
  if (url.slice(comma - 7, comma).toLowerCase() === ";base64") {
    const padding = url.endsWith("==") ? 2 : url.endsWith("=") ? 1 : 0;
    return Math.floor((length * 3) / 4) - padding > maxBytes;
  }
  // A percent escape is one byte; others are UTF-8.
  if (length * 3 <= maxBytes || length > maxBytes * 3) {
    return length > maxBytes;
  }
  let bytes = length;
  for (let i = start; i < url.length; i++) {
    const point = url.codePointAt(i) ?? 0;
    if (point > 0x7f) {
      bytes += point < 0x800 ? 1 : 2;
      i += Number(point > 0xffff);
    } else if (
      point === 0x25 &&
      isHexDigit(url.charCodeAt(i + 1)) &&
      isHexDigit(url.charCodeAt(i + 2))
    ) {
      bytes -= 2;
      i += 2;
    }
  }
  return bytes > maxBytes;
}

export function chatFilePreviewSource(file: ChatFile): string | null {
  if (file.kind !== "image" || file.deleted) return null;
  if (file.sandbox) {
    const path = sandboxFilePath(file.sandbox.sessionId, file.sandbox.name);
    return sandboxFileForSrc(path) !== null ? path : null;
  }
  return file.dataUrl && INLINE_RASTER.test(file.dataUrl) ? file.dataUrl : null;
}
