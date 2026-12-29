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
// A cut over the size limit goes down to this, so the next pictures fit without another cut.
export const MCP_IMAGE_CHARS_AFTER_TRIM = MAX_TOTAL_MCP_IMAGE_CHARS / 2;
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
  exchanges.forEach((exchange, e) => {
    for (const images of exchange) exchangeOf.set(images, e);
  });
  const results: { b: number; r: number; candidates: McpImage[] }[] = [];
  const turns = new Map<number | string, Turn>();
  for (let b = batches.length - 1; b >= 0; b--) {
    for (let r = batches[b].length - 1; r >= 0; r--) {
      const exchange = exchangeOf.get(batches[b][r]) ?? `${b}:${r}`;
      const turn = turns.get(exchange) ?? { admitted: 0, calls: [] };
      turns.set(exchange, turn);
      const candidates = bounded(batches[b][r]);
      // The loop admits each result's head; the budget drops oldest.
      const live = candidates.slice(0, Math.min(MAX_MODEL_IMAGES, MAX_TOTAL_MCP_IMAGES - turn.admitted));
      turn.admitted += live.length;
      turn.calls.push({ live, rest: candidates.slice(live.length) });
      results.push({ b, r, candidates });
    }
  }
  const sent = steppedWindow([...turns.values()].reverse(), uncapped);
  const out: McpImage[][][] = batches.map((batch) => batch.map(() => []));
  for (const { b, r, candidates } of results) {
    out[b][r] = withReturned(batches[b][r], candidates.filter((image) => sent.has(image)));
  }
  return out;
}

/** Parallel calls, newest first: pictures for the model, and more in case the backend can't decode some. */
type Turn = { admitted: number; calls: { live: McpImage[]; rest: McpImage[] }[] };
/** `at` counts the admitted pictures of the chat. A spare has the position of its result's first one. */
type Placed = { image: McpImage; at: number };

/** What fits the size limit from one turn that starts at `start`, without the pictures before `cut`. */
function fitOneTurn({ admitted, calls }: Turn, start: number, cut: number): { pictures: Placed[]; spares: Placed[] } {
  let charsLeft = MAX_TOTAL_MCP_IMAGE_CHARS;
  const fits = (image: McpImage) => {
    if (image.data.length > charsLeft) return false;
    charsLeft -= image.data.length;
    return true;
  };
  let first = start + admitted;
  const fitted = calls.map(({ live, rest }) => {
    first -= live.length;
    const kept = live.map((image, i) => ({ image, at: first + i })).filter(({ at }) => at >= cut);
    const pictures = kept.filter(({ image }) => fits(image));
    const more = rest.slice();
    while (pictures.length < kept.length && more.length > 0) {
      const image = more.shift()!;
      if (fits(image)) pictures.push({ image, at: first + live.length - 1 });
    }
    return { pictures, more: first >= cut ? more.map((image) => ({ image, at: first })) : [] };
  });
  // Spares take only what the pictures leave.
  const spares: Placed[] = [];
  for (const spare of fitted.flatMap(({ more }) => more)) {
    if (spares.length < DECODE_FAILURE_ALLOWANCE && fits(spare.image)) spares.push(spare);
  }
  return { pictures: fitted.reverse().flatMap(({ pictures }) => pictures), spares };
}

/**
 * The pictures sent. Replays the chat oldest first, so the cut moves in steps and only forward: every
 * change of an earlier picture makes the model read the chat again from there.
 */
function steppedWindow(turns: readonly Turn[], uncapped: boolean): Set<McpImage> {
  let admitted = 0;
  let pictures: Placed[] = [];
  let spares: Placed[] = [];
  const size = (placed: Placed[]) => placed.reduce((n, { image }) => n + image.data.length, 0);
  for (const turn of turns) {
    const start = admitted;
    admitted += turn.admitted;
    // The count limit goes first, so a picture it drops takes no space.
    const cut = uncapped ? 0 : admitted - steppedKeep(admitted, MAX_TOTAL_MCP_IMAGES);
    const added = fitOneTurn(turn, start, cut);
    const kept = ({ at }: Placed) => at >= cut;
    const older = pictures.filter(kept);
    spares = [...added.spares, ...spares.filter(kept)].slice(0, DECODE_FAILURE_ALLOWANCE);
    let chars = size(older) + size(added.pictures) + size(spares);
    if (chars > MAX_TOTAL_MCP_IMAGE_CHARS) {
      // Older spares go before any picture.
      spares = added.spares;
      chars = size(older) + size(added.pictures) + size(spares);
    }
    if (chars > MAX_TOTAL_MCP_IMAGE_CHARS) {
      // Large pictures keep the newest few, and only the limit itself cuts below that.
      while (
        older.length > 0 &&
        (chars > MAX_TOTAL_MCP_IMAGE_CHARS ||
          (chars > MCP_IMAGE_CHARS_AFTER_TRIM && older.length + added.pictures.length > MCP_IMAGE_TRIM_STEP))
      ) {
        chars -= older.shift()!.image.data.length;
      }
    }
    pictures = [...older, ...added.pictures];
  }
  return new Set([...pictures, ...spares].map(({ image }) => image));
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
