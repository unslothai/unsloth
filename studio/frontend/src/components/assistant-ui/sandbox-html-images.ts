// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { DefaultTreeAdapterMap } from "parse5";
import { isLaterVersion, sandboxFilePath, splitSideSession } from "./sandbox-files.ts";
import type { SandboxHtmlTarget } from "./sandbox-html-open.ts";

// Set only for explicitly opened files, never inferred.
export const sandboxHtmlOrigins = new WeakMap<Blob, SandboxHtmlTarget>();

const MAX_IMAGES = 256;
const MAX_BYTES = 48 * 1024 * 1024;
// Under the browser agent's 4 s page-answer wait.
const DEADLINE_MS = 3_000;
const ascii = (bytes: Uint8Array, at: number, text: string) =>
  [...text].every((char, i) => bytes[at + i] === char.charCodeAt(0));
// The route types files by name and follows links, so check the bytes too.
const SIGNATURES: Record<string, (bytes: Uint8Array) => boolean> = {
  "image/png": (b) => b[0] === 0x89 && ascii(b, 1, "PNG"),
  "image/jpeg": (b) => b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff,
  "image/gif": (b) => ascii(b, 0, "GIF8"),
  "image/webp": (b) => ascii(b, 0, "RIFF") && ascii(b, 8, "WEBP"),
  "image/bmp": (b) => ascii(b, 0, "BM"),
  "image/avif": (b) => ascii(b, 4, "ftyp"),
};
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
  { sessionId, file, pictures, onMissing }: SandboxHtmlTarget,
  fetchFile: typeof fetch,
  {
    signal,
    maxBytes = MAX_BYTES,
    deadlineMs = DEADLINE_MS,
    onLaterVersion,
  }: { signal?: AbortSignal; maxBytes?: number; deadlineMs?: number; onLaterVersion?: (name: string) => void } = {},
): Promise<string> {
  if (!/<img[\s/]/i.test(html)) {
    return html;
  }
  const folder = file.slice(0, file.lastIndexOf("/") + 1);
  if (folder.split("/").some((part) => part === ".." || part === ".")) {
    return html;
  }
  const refs = await imageReferences(html);
  const missing = pictures && new Set(refs.keys());
  const patches: Array<Location & { url: string }> = [];
  const pending = refs.entries();
  let remaining = Math.min(maxBytes, MAX_BYTES);
  const stop = new AbortController();
  const abort = () => stop.abort();
  const timer = setTimeout(abort, deadlineMs);
  signal?.addEventListener("abort", abort);
  if (signal?.aborted) abort();
  // authFetch's token refresh can outlive the signal.
  const stopped = new Promise<void>((resolve) => stop.signal.addEventListener("abort", () => resolve()));
  async function worker() {
    for (const [path, locations] of pending) {
      if (stop.signal.aborted || remaining <= 0) {
        return;
      }
      try {
        const filename = folder + path;
        const version = pictures?.[filename];
        if (pictures && (typeof version !== "string" || !/^[0-9a-f]{64}$/.test(version))) continue;
        const address = version
          ? `/api/inference/sandbox-page?${new URLSearchParams({ session_id: splitSideSession(sessionId).sessionId, filename, version })}`
          : sandboxFilePath(sessionId, filename);
        const response = await fetchFile(address, { signal: stop.signal });
        const mime = response.headers.get("content-type") ?? "";
        const size = Number(response.headers.get("content-length"));
        const cost = size * locations.length;
        if (
          stop.signal.aborted ||
          !response.ok ||
          !Object.hasOwn(SIGNATURES, mime) ||
          !Number.isSafeInteger(size) ||
          cost > remaining
        ) {
          await response.body?.cancel();
          continue;
        }
        remaining -= cost;
        const bytes = new Uint8Array(await response.arrayBuffer());
        if (stop.signal.aborted || bytes.length !== size || !SIGNATURES[mime](bytes)) {
          continue;
        }
        let binary = "";
        for (let i = 0; i < bytes.length; i += 8192) {
          binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
        }
        const url = `data:${mime};base64,${btoa(binary)}`;
        missing?.delete(path);
        for (const loc of locations) {
          patches.push({ ...loc, url });
        }
        if (isLaterVersion(response)) onLaterVersion?.(path);
      } catch {
        // Keep original src.
      }
    }
  }
  try {
    await Promise.race([Promise.all(Array.from({ length: Math.min(4, refs.size) }, worker)), stopped]);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", abort);
  }
  // Don't let a downloaded report silently load a newer plot from beside it.
  const first = missing?.values().next().value;
  if (first && !signal?.aborted) onMissing?.(first);
  for (const path of missing ?? []) {
    for (const loc of refs.get(path) ?? []) patches.push({ ...loc, url: "data:," });
  }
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
