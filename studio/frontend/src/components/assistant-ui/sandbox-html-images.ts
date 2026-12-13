// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DefaultTreeAdapterMap } from "parse5";
import { sandboxFilePath } from "./sandbox-files.ts";
import type { SandboxHtmlTarget } from "./sandbox-html-open.ts";

// Keep the original blob for source, download and tab reuse. Only explicitly
// opened sandbox files have an origin; never infer one from a tab key or HTML.
export const sandboxHtmlOrigins = new WeakMap<Blob, SandboxHtmlTarget>();

// Limit network work and expansion (48 MiB of image files becomes 64 MiB
// of base64). Count repeated references even though they share one fetch.
const MAX_IMAGES = 256;
const MAX_BYTES = 48 * 1024 * 1024;
const IMAGE_TYPE = /^image\/(png|jpeg|gif|webp|bmp|avif)$/;
const RASTER = /\.(png|jpe?g|gif|webp|bmp|avif)$/i;

function relativeImage(src: string): string | null {
  const path = src.trim().split(/[?#]/, 1)[0];
  if (!RASTER.test(path)) {
    return null;
  }
  try {
    const parts = path.split("/").map(decodeURIComponent);
    if (
      parts.some(
        (part) => !part || part === ".." || /[\\/:%\p{Cc}]/u.test(part),
      )
    ) {
      return null;
    }
    return parts.filter((part) => part !== ".").join("/");
  } catch {
    return null;
  }
}

type Location = { startOffset: number; endOffset: number };

// Parse without a DOM: parsing untrusted HTML in the app document can issue
// requests outside the preview CSP. Patch only src, preserving scripts and markup.
async function imageReferences(html: string) {
  const { parse } = await import("parse5");
  const nodes: DefaultTreeAdapterMap["node"][] = [
    parse(html, { sourceCodeLocationInfo: true }),
  ];
  const refs = new Map<string, Location[]>();
  while (nodes.length > 0) {
    const node = nodes.pop();
    if (!node) {
      break;
    }
    if ("childNodes" in node) {
      for (let i = node.childNodes.length - 1; i >= 0; i--) {
        nodes.push(node.childNodes[i]);
      }
    }
    if (!("tagName" in node)) {
      continue;
    }
    if (
      node.tagName === "base" &&
      node.attrs.some((attr) => attr.name === "href")
    ) {
      return new Map<string, Location[]>();
    }
    if (node.tagName !== "img") {
      continue;
    }
    const loc = node.sourceCodeLocation?.attrs?.src;
    const path = relativeImage(
      node.attrs.find((attr) => attr.name === "src")?.value ?? "",
    );
    if (!(loc && path)) {
      continue;
    }
    const existing = refs.get(path);
    if (existing) {
      existing.push(loc);
    } else if (refs.size < MAX_IMAGES) {
      refs.set(path, [loc]);
    }
  }

  return refs;
}

export async function embedSandboxImages(
  html: string,
  { sessionId, file }: SandboxHtmlTarget,
  fetchFile: typeof fetch,
  signal?: AbortSignal,
): Promise<string> {
  if (!/<img\s/i.test(html)) {
    return html;
  }
  const folder = file.slice(0, file.lastIndexOf("/") + 1);
  if (folder.split("/").some((part) => part === ".." || part === ".")) {
    return html;
  }
  const refs = await imageReferences(html);
  const patches: Array<Location & { url: string }> = [];
  const pending = refs.entries();
  let remaining = MAX_BYTES;
  async function worker() {
    for (const [path, locations] of pending) {
      if (signal?.aborted || !remaining) {
        return;
      }
      try {
        const response = await fetchFile(
          sandboxFilePath(sessionId, `${folder}${path}`),
          { signal },
        );
        const mime = response.headers.get("content-type") ?? "";
        const size = Number(response.headers.get("content-length"));
        const cost = size * locations.length;
        if (
          !response.ok ||
          !IMAGE_TYPE.test(mime) ||
          !Number.isSafeInteger(size) ||
          size <= 0 ||
          cost > remaining
        ) {
          await response.body?.cancel();
          continue;
        }
        remaining -= cost;
        const bytes = new Uint8Array(await response.arrayBuffer());
        if (bytes.length !== size) {
          continue;
        }
        let binary = "";
        for (let i = 0; i < bytes.length; i += 8192) {
          binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
        }
        const url = `data:${mime};base64,${btoa(binary)}`;
        for (const loc of locations) {
          patches.push({ ...loc, url });
        }
      } catch {
        // Missing images must not prevent opening the rest of the document.
      }
    }
  }
  await Promise.all(Array.from({ length: Math.min(4, refs.size) }, worker));
  let result = "";
  let offset = 0;
  for (const { startOffset, endOffset, url } of patches.sort(
    (a, b) => a.startOffset - b.startOffset,
  )) {
    result += `${html.slice(offset, startOffset)}src="${url}"`;
    offset = endOffset;
  }
  return result + html.slice(offset);
}
