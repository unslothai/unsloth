// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export const MCP_IMAGES_MARKER = "\n__MCP_IMAGES__:";

export interface McpImage {
  data: string;
  mimeType: string;
  returned?: number;
}

export function isMcpImageArray(value: unknown): value is McpImage[] {
  return (
    Array.isArray(value) &&
    value.length > 0 &&
    value.every(
      (image) =>
        typeof image === "object" &&
        image !== null &&
        typeof (image as Record<string, unknown>).data === "string" &&
        typeof (image as Record<string, unknown>).mimeType === "string",
    )
  );
}

export function splitMcpImages(result: string): {
  text: string;
  images: McpImage[];
} {
  const idx = result.lastIndexOf(MCP_IMAGES_MARKER);
  if (idx === -1) return { text: result, images: [] };
  let images: unknown;
  try {
    images = JSON.parse(result.slice(idx + MCP_IMAGES_MARKER.length));
  } catch {
    return { text: result, images: [] };
  }
  if (!isMcpImageArray(images)) return { text: result, images: [] };
  return { text: result.slice(0, idx), images };
}

export function mcpImagesEnvelope(images: McpImage[]): string {
  return MCP_IMAGES_MARKER + JSON.stringify(images);
}

export const MAX_TOTAL_MCP_IMAGES = 8;
// Mirrors IMAGE_TRIM_STEP in mcp_images.py.
export const MCP_IMAGE_TRIM_STEP = 4;
// Mirrors the backend's per-result limit.
export const MAX_MODEL_IMAGES = 4;
// Mirrors LOCAL_MAX_IMAGES_PER_TURN in mcp_images.py.
export const LOCAL_MAX_IMAGES_PER_TURN = 1;
// Spares, as the backend counts only decodable images.
export const DECODE_FAILURE_ALLOWANCE = 4;
export const MAX_TOTAL_MCP_IMAGE_CHARS = 12_000_000;
// Matches the backend's payload and MIME char limits.
export const MAX_MCP_IMAGE_MIME_CHARS = 256;

export function isImageToolName(name: unknown, importedFrom?: unknown): boolean {
  // Mirrors is_image_tool in mcp_images.py.
  return (
    typeof name === "string" &&
    (name === "view_image" ||
      name === "computer" ||
      name === "browser_screenshot" ||
      name.startsWith("mcp__") ||
      (name === "Read" && importedFrom === "claude") ||
      (name === "read" && importedFrom === "pi"))
  );
}

/** Mirrors stepped_keep in mcp_images.py. */
export function steppedKeep(count: number, limit: number, step = MCP_IMAGE_TRIM_STEP): number {
  if (limit <= 0) return 0;
  if (count <= limit) return count;
  const s = limit >= step ? step : 1;
  return count - Math.ceil((count - limit) / s) * s;
}

interface EnvelopeCarrier {
  role?: string;
  name?: string;
  content?: unknown;
}

export function planMcpImageBound(
  batches: readonly (readonly (readonly McpImage[])[])[],
  {
    localMarkers = false,
    exchanges = batches,
    uncapped = false,
  }: {
    localMarkers?: boolean;
    exchanges?: readonly (readonly (readonly McpImage[])[])[];
    uncapped?: boolean;
  } = {},
): McpImage[][][] {
  if (!localMarkers) return planSteppedBound(batches, exchanges, uncapped);
  let budget = MAX_TOTAL_MCP_IMAGES;
  let spare = DECODE_FAILURE_ALLOWANCE;
  let charsLeft = MAX_TOTAL_MCP_IMAGE_CHARS;
  const perResult = LOCAL_MAX_IMAGES_PER_TURN;
  const out: McpImage[][][] = batches.map((batch) => batch.map(() => []));
  for (let b = batches.length - 1; b >= 0; b--) {
    const batch = batches[b];
    const room = Math.min(budget, perResult);
    let allowance = room + spare;
    let taken = 0;
    for (let r = batch.length - 1; r >= 0; r--) {
      const images = batch[r];
      const keep: McpImage[] = [];
      for (const image of images) {
        if (keep.length >= allowance) break;
        if (image.mimeType.length > MAX_MCP_IMAGE_MIME_CHARS) continue;
        const cost = image.data.length;
        if (charsLeft - cost < 0) continue;
        charsLeft -= cost;
        keep.push(image);
      }
      allowance -= keep.length;
      taken += keep.length;
      out[b][r] = withReturned(images, keep);
    }
    const charged = Math.min(taken, room);
    budget -= charged;
    spare -= taken - charged;
  }
  return out;
}

// Mirrors _UNDECODABLE_PREFIXES in mcp_images.py.
const UNDECODABLE_PREFIXES = ["<svg", "<?xml", "<!DOCTYPE", "<html", "{", "["];

/** Mirrors _sniffed_undecodable in mcp_images.py. */
export function sniffedUndecodable(image: McpImage): boolean {
  let head: string;
  try {
    head = atob(image.data.slice(0, 32));
  } catch {
    return false;
  }
  let start = 0;
  while (start < head.length && " \t\n\r\v\f".includes(head[start])) start++;
  head = head.slice(start, start + 16);
  return UNDECODABLE_PREFIXES.some((prefix) => head.startsWith(prefix));
}

function withReturned(images: readonly McpImage[], keep: McpImage[]): McpImage[] {
  if (keep.length === images.length) return images.slice();
  const returned = Math.max(images[0]?.returned ?? 0, images.length);
  return keep.length > 0 ? [{ ...keep[0], returned }, ...keep.slice(1)] : [];
}

function planSteppedBound(
  batches: readonly (readonly (readonly McpImage[])[])[],
  exchanges: readonly (readonly (readonly McpImage[])[])[],
  uncapped: boolean,
): McpImage[][][] {
  const bounded = (images: readonly McpImage[]) =>
    images.filter(
      (image) => image.mimeType.length <= MAX_MCP_IMAGE_MIME_CHARS && !sniffedUndecodable(image),
    );
  const exchangeOf = new Map<readonly McpImage[], number>();
  let total = 0;
  exchanges.forEach((exchange, e) => {
    let admitted = 0;
    for (const images of exchange) {
      exchangeOf.set(images, e);
      admitted += Math.min(MAX_MODEL_IMAGES, bounded(images).length);
    }
    total += Math.min(MAX_TOTAL_MCP_IMAGES, admitted);
  });
  let budget = uncapped ? total : steppedKeep(total, MAX_TOTAL_MCP_IMAGES);
  let spare = DECODE_FAILURE_ALLOWANCE;
  let charsLeft = MAX_TOTAL_MCP_IMAGE_CHARS;
  const admittedBefore = new Map<number | string, number>();
  const sentBefore = new Map<number | string, number>();
  const out: McpImage[][][] = batches.map((batch) => batch.map(() => []));
  for (let b = batches.length - 1; b >= 0; b--) {
    for (let r = batches[b].length - 1; r >= 0; r--) {
      const images = batches[b][r];
      const e = exchangeOf.get(images) ?? `${b}:${r}`;
      const candidates = bounded(images);
      const capRoom = Math.max(0, MAX_TOTAL_MCP_IMAGES - (admittedBefore.get(e) ?? 0));
      // The loop admits each result's head; the budget drops oldest.
      const live = candidates.slice(0, Math.min(MAX_MODEL_IMAGES, capRoom));
      const shown = live.slice(Math.max(0, live.length - budget));
      const keep = new Set<McpImage>();
      const take = (image: McpImage) => {
        if (charsLeft - image.data.length < 0) return false;
        charsLeft -= image.data.length;
        keep.add(image);
        return true;
      };
      let sent = 0;
      for (const image of shown) if (take(image)) sent++;
      const rest = candidates.slice(live.length);
      while (sent < shown.length && rest.length > 0) if (take(rest.shift()!)) sent++;
      budget -= sent;
      const before = sentBefore.get(e) ?? 0;
      if (shown.length === live.length) {
        for (const image of rest) {
          if (spare <= 0) break;
          if (sent < MAX_MODEL_IMAGES && before + sent < MAX_TOTAL_MCP_IMAGES) break;
          if (take(image)) spare--;
        }
      }
      admittedBefore.set(e, (admittedBefore.get(e) ?? 0) + live.length);
      sentBefore.set(e, before + Math.min(MAX_MODEL_IMAGES, keep.size));
      out[b][r] = withReturned(images, images.filter((image) => keep.has(image)));
    }
  }
  return out;
}

export function boundMcpImageEnvelopes<T extends EnvelopeCarrier>(
  messages: readonly T[],
  { localMarkers = false, uncapped = false }: { localMarkers?: boolean; uncapped?: boolean } = {},
): T[] {
  const out = messages.slice();
  type Carrier = { index: number; text: string; images: McpImage[] };
  const carriers: Carrier[] = [];
  for (let i = 0; i < out.length; i++) {
    const message = out[i];
    if (!message || message.role !== "tool") continue;
    if (typeof message.content !== "string") continue;
    const { text, images } = splitMcpImages(message.content);
    if (images.length === 0) continue;
    if (
      typeof message.name === "string" &&
      message.name &&
      !isImageToolName(message.name)
    ) {
      out[i] = { ...message, content: text };
      continue;
    }
    carriers.push({ index: i, text, images });
  }
  const batches: Carrier[][] = [];
  for (const carrier of carriers) {
    const previous = batches[batches.length - 1];
    const last = previous?.[previous.length - 1];
    let sameBatch = localMarkers && last !== undefined;
    for (let j = (last?.index ?? 0) + 1; sameBatch && j < carrier.index; j++) {
      if (out[j]?.role !== "tool") sameBatch = false;
    }
    if (sameBatch && previous) previous.push(carrier);
    else batches.push([carrier]);
  }
  const exchanges: McpImage[][][] = [];
  carriers.forEach((carrier, c) => {
    const previous = carriers[c - 1];
    let adjacent = previous !== undefined;
    for (let j = (previous?.index ?? 0) + 1; adjacent && j < carrier.index; j++) {
      if (out[j]?.role !== "tool") adjacent = false;
    }
    if (adjacent) exchanges[exchanges.length - 1].push(carrier.images);
    else exchanges.push([carrier.images]);
  });
  const plan = planMcpImageBound(
    batches.map((batch) => batch.map((carrier) => carrier.images)),
    { localMarkers, exchanges, uncapped },
  );
  batches.forEach((batch, b) =>
    batch.forEach((carrier, r) => {
      const kept = plan[b][r];
      if (kept.length === carrier.images.length) return;
      out[carrier.index] = {
        ...out[carrier.index],
        content:
          kept.length > 0
            ? carrier.text + mcpImagesEnvelope(kept)
            : carrier.text,
      };
    }),
  );
  return out;
}

export function stripMcpImageEnvelopes<T extends EnvelopeCarrier>(
  messages: readonly T[],
): T[] {
  return messages.map((message) => {
    if (!message || message.role !== "tool") return message;
    if (typeof message.content !== "string") return message;
    const { text, images } = splitMcpImages(message.content);
    return images.length === 0 ? message : { ...message, content: text };
  });
}
