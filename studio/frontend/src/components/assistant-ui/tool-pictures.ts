// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { findCodeBlockRegions, isInRegion } from "../../lib/latex.ts";
import { SANDBOX_RUN_TOOLS, isSandboxToolResult, sandboxFileForSrc } from "./sandbox-files.ts";
import { carriesImages } from "./tool-fold-exemptions.ts";

/** More than this is a run of frames or a build's assets, which stays in the card. */
export const MAX_PICTURES_BELOW_CARD = 4;

type Part = {
  readonly type: string;
  readonly text?: unknown;
  readonly toolCallId?: string;
  readonly toolName?: string;
  readonly args?: unknown;
  readonly result?: unknown;
};

export type PictureCopy = { readonly data: string; readonly mimeType: string };

const IMAGE_RE =
  /(?<!\\)!\[(?:[^[\]]|\[[^[\]]*\])*\]\(\s*(?:<([^>\n]*)>|((?:[^\s()]|\([^\s()]*\))+))|<img\s[^>]*?\bsrc=["']([^"']+)/gi;

function filesShownIn(text: string): (string | null)[] {
  const images = [...text.matchAll(IMAGE_RE)];
  if (images.length === 0) return [];
  const code = findCodeBlockRegions(text);
  return images
    .filter((match) => !isInRegion(match.index, code))
    .map(([, bracketed, bare, html]) => sandboxFileForSrc(bracketed ?? bare ?? html ?? ""));
}

function isViewOf(part: Part, name: string): boolean {
  const path = (part.args as { path?: unknown } | null)?.path;
  if (part.toolName !== "view_image" || typeof path !== "string" || !carriesImages(part.result)) {
    return false;
  }
  // null: an absolute path, which the tool takes too.
  const file = sandboxFileForSrc(path);
  return file === null ? path.replaceAll("\\", "/").endsWith(`/${name}`) : file === name;
}

/** The pictures of one run that nothing after it in the reply shows. */
export function picturesBelowCard(
  parts: readonly Part[],
  toolCallId: string,
  images: readonly string[],
): string[] {
  if (images.length === 0 || images.length > MAX_PICTURES_BELOW_CARD) return [];
  const later = parts.slice(parts.findIndex((part) => part.toolCallId === toolCallId) + 1);
  const shown = new Set(
    later.flatMap((part) => {
      if (part.type === "text" && typeof part.text === "string") return filesShownIn(part.text);
      if (!SANDBOX_RUN_TOOLS.has(part.toolName ?? "") || !isSandboxToolResult(part.result)) return [];
      const { images: rewritten } = part.result as unknown as { images: string[] };
      return rewritten.length > MAX_PICTURES_BELOW_CARD ? [] : rewritten;
    }),
  );
  return images.filter((name) => !shown.has(name));
}

/** The copy a later view_image call took of the picture, which stays right once the file changes. */
export function viewedCopy(parts: readonly Part[], toolCallId: string, name: string) {
  const index = parts.findIndex((part) => part.toolCallId === toolCallId);
  const view = parts.slice(index + 1).find((part) => isViewOf(part, name));
  return view && (view.result as { images: PictureCopy[] }).images[0];
}

/** Whether a view_image call opened a picture that an earlier run already shows below its card. */
export function viewsPictureBelowCard(parts: readonly Part[], toolCallId: string): boolean {
  const index = parts.findIndex((part) => part.toolCallId === toolCallId);
  const view = parts[index];
  if (view?.toolName !== "view_image") return false;
  return parts.slice(0, index).some((part) => {
    if (!SANDBOX_RUN_TOOLS.has(part.toolName ?? "") || !isSandboxToolResult(part.result)) return false;
    const { images, sessionId } = part.result as unknown as { images: string[]; sessionId: string };
    const viewed = images.filter((name) => isViewOf(view, name));
    if (sessionId === "" || viewed.length === 0) return false;
    const below = picturesBelowCard(parts, part.toolCallId ?? "", images);
    return viewed.some((name) => below.includes(name));
  });
}
