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

/** Check an inline image without decoding or making a copy of the payload. */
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
  // Each percent escape represents one byte; other characters are UTF-8.
  if (length * 3 <= maxBytes || length > maxBytes * 3) {
    return length > maxBytes;
  }
  let bytes = length;
  for (let i = start; i < url.length; i++) {
    const point = url.codePointAt(i) ?? 0;
    if (point > 0x7f) {
      // A non-ASCII code point occupies one or two more UTF-8 bytes than UTF-16 units.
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

const HTML_NAME = /\.(html?|xhtml)$/i;
const TEXT_NAME =
  /\.(txt|log|md|markdown|mdx|json|jsonl|ya?ml|toml|ini|cfg|conf|csv|tsv|xml|py|js|mjs|cjs|ts|tsx|jsx|css|scss|sh|bash|zsh|rs|go|java|kt|c|cc|cpp|h|hpp|cs|rb|php|swift|sql|r|lua|pl|tex)$/i;
// Read whole into memory and highlighted, so keep it to what a person would scroll through.
export const MAX_TEXT_PREVIEW_BYTES = 512 * 1024;

export type ChatFilePreviewKind = "image" | "html" | "text";

/** How the Files popover can show a file, or null when it can only be saved. */
export function chatFilePreviewKind(
  file: ChatFile,
): ChatFilePreviewKind | null {
  if (chatFilePreviewSource(file) !== null) return "image";
  if (file.text != null) return file.kind === "html" ? "html" : "text";
  if (!file.sandbox || file.kind === "image") return null;
  if ((file.sizeBytes ?? 0) > MAX_TEXT_PREVIEW_BYTES) return null;
  const name = file.sandbox.name;
  if (HTML_NAME.test(name)) return "html";
  return TEXT_NAME.test(name) ? "text" : null;
}

export function chatFilePreviewSource(file: ChatFile): string | null {
  if (file.kind !== "image") return null;
  if (file.sandbox) {
    const path = sandboxFilePath(file.sandbox.sessionId, file.sandbox.name);
    return sandboxFileForSrc(path) !== null ? path : null;
  }
  return file.dataUrl && INLINE_RASTER.test(file.dataUrl) ? file.dataUrl : null;
}
