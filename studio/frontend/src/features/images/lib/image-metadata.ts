// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
import {
  detailerFromInfotext,
  detailerInfotextNotApplied,
  detailerRecordOf,
  type DetailerRecord,
} from "./detailer.ts";
import { type ExtendCanvas, extendCanvasOf } from "./inpaint-options.ts";
import type { DraftSpec } from "../api";
import { xyGridCellSize } from "../image-size.ts";
import { parseHiresInfotext } from "./hires-choice.ts";
import { SAMPLER_LABELS, SCHEDULE_LABELS } from "./sampler-choice.ts";
import type { SdControlsCapability } from "./sd-controls.ts";

export interface EmbeddedRecipe {
  recipe?: string;
  parameters?: string;
  comfyPrompt?: string;
}

type Bytes = Uint8Array<ArrayBuffer>;

const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
const TEXT_CHUNKS = new Set(["tEXt", "iTXt", "zTXt"]);
const RECIPE_KEY = "unsloth";
const PARAMETERS_KEY = "parameters";
const MAKER_NOTE_PREFIX = "Unsloth\0";
const SOFTWARE = "Unsloth";
const COMFY_EXIF_PREFIX = "prompt:";

interface Chunk {
  type: string;
  start: number;
  end: number;
  data: number;
}

function concat(parts: Uint8Array[]): Bytes {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.length;
  }
  return out;
}

function ascii(bytes: Uint8Array, start: number, end: number): string {
  return String.fromCharCode(...bytes.subarray(start, end));
}

function isPng(bytes: Uint8Array): boolean {
  return bytes.length >= 8 && PNG_SIGNATURE.every((b, i) => bytes[i] === b);
}

function pngChunks(bytes: Uint8Array): Chunk[] | null {
  if (!isPng(bytes)) {
    return null;
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const chunks: Chunk[] = [];
  let offset = 8;
  while (offset + 12 <= bytes.length) {
    const end = offset + 12 + view.getUint32(offset);
    if (end > bytes.length) {
      return null;
    }
    const type = ascii(bytes, offset + 4, offset + 8);
    chunks.push({ type, start: offset, end, data: offset + 8 });
    offset = end;
    if (type === "IEND") {
      return chunks;
    }
  }
  return null;
}

export function pngTextChunks(bytes: Uint8Array): Record<string, string> {
  const out: Record<string, string> = {};
  for (const c of pngChunks(bytes) ?? []) {
    const data = bytes.subarray(c.data, c.end - 4);
    const nul = data.indexOf(0);
    if (nul <= 0 || (c.type !== "tEXt" && c.type !== "iTXt")) {
      continue;
    }
    const key = ascii(data, 0, nul);
    if (c.type === "tEXt") {
      out[key] = new TextDecoder("latin1").decode(data.subarray(nul + 1));
      continue;
    }
    if (data[nul + 1] !== 0) {
      continue;
    }
    const lang = data.indexOf(0, nul + 3);
    const translated = lang < 0 ? -1 : data.indexOf(0, lang + 1);
    if (translated >= 0) {
      out[key] = new TextDecoder().decode(data.subarray(translated + 1));
    }
  }
  return out;
}

export function copyPngTextChunks(source: Uint8Array, target: Bytes): Bytes {
  const from = pngChunks(source);
  const into = pngChunks(target);
  if (!from || !into || into[0]?.type !== "IHDR") {
    return target;
  }
  const parts: Uint8Array[] = [target.subarray(0, into[0].end)];
  for (const c of from) {
    if (TEXT_CHUNKS.has(c.type)) parts.push(source.subarray(c.start, c.end));
  }
  for (const c of into.slice(1)) {
    if (!TEXT_CHUNKS.has(c.type)) parts.push(target.subarray(c.start, c.end));
  }
  return concat(parts);
}

export function pngRecipe(bytes: Uint8Array): EmbeddedRecipe {
  const text = pngTextChunks(bytes);
  const out: EmbeddedRecipe = {
    recipe: text[RECIPE_KEY],
    parameters: text[PARAMETERS_KEY],
  };
  if (text.prompt?.trimStart().startsWith("{")) {
    out.comfyPrompt = text.prompt;
  }
  return out;
}

// EXIF is big-endian TIFF as piexif writes it, so AUTOMATIC1111 reads it back.

interface IfdEntry {
  tag: number;
  type: number;
  count: number;
  value: Uint8Array;
}

const ASCII = 2;
const LONG = 4;
const UNDEFINED = 7;

function asciiValue(text: string): Uint8Array {
  return new Uint8Array([...text].map((c) => c.charCodeAt(0) & 0x7f).concat(0));
}

function userComment(text: string): Uint8Array {
  const out = new Uint8Array(8 + text.length * 2);
  out.set([0x55, 0x4e, 0x49, 0x43, 0x4f, 0x44, 0x45, 0]); // "UNICODE\0", then UTF-16BE
  const view = new DataView(out.buffer);
  for (let i = 0; i < text.length; i++)
    view.setUint16(8 + i * 2, text.charCodeAt(i));
  return out;
}

function ifdSize(entries: IfdEntry[]): number {
  const external = entries.reduce(
    (n, e) =>
      n + (e.value.length > 4 ? e.value.length + (e.value.length & 1) : 0),
    0,
  );
  return 2 + entries.length * 12 + 4 + external;
}

function writeIfd(out: Uint8Array, at: number, entries: IfdEntry[]): void {
  const view = new DataView(out.buffer);
  view.setUint16(at, entries.length);
  let data = at + 2 + entries.length * 12 + 4;
  entries.forEach((e, i) => {
    const slot = at + 2 + i * 12;
    view.setUint16(slot, e.tag);
    view.setUint16(slot + 2, e.type);
    view.setUint32(slot + 4, e.count);
    if (e.value.length <= 4) {
      out.set(e.value, slot + 8);
    } else {
      view.setUint32(slot + 8, data);
      out.set(e.value, data);
      data += e.value.length + (e.value.length & 1);
    }
  });
  view.setUint32(at + 2 + entries.length * 12, 0);
}

export function buildExif(meta: EmbeddedRecipe): Bytes | null {
  const exifEntries: IfdEntry[] = [];
  if (meta.parameters) {
    const v = userComment(meta.parameters);
    exifEntries.push({
      tag: 0x9286,
      type: UNDEFINED,
      count: v.length,
      value: v,
    });
  }
  if (meta.recipe) {
    const v = concat([
      new TextEncoder().encode(MAKER_NOTE_PREFIX),
      new TextEncoder().encode(meta.recipe),
    ]);
    exifEntries.push({
      tag: 0x927c,
      type: UNDEFINED,
      count: v.length,
      value: v,
    });
  }
  if (exifEntries.length === 0) {
    return null;
  }
  exifEntries.sort((a, b) => a.tag - b.tag);
  const software = asciiValue(SOFTWARE);
  const ifd0: IfdEntry[] = [
    { tag: 0x0131, type: ASCII, count: software.length, value: software },
    { tag: 0x8769, type: LONG, count: 1, value: new Uint8Array(4) },
  ];
  const exifAt = 8 + ifdSize(ifd0);
  new DataView(ifd0[1].value.buffer).setUint32(0, exifAt);
  const out = new Uint8Array(exifAt + ifdSize(exifEntries));
  out.set([0x4d, 0x4d, 0, 0x2a, 0, 0, 0, 8]);
  writeIfd(out, 8, ifd0);
  writeIfd(out, exifAt, exifEntries);
  return out;
}

const EXIF_HEADER = [0x45, 0x78, 0x69, 0x66, 0, 0];
const JPEG_SEGMENT_MAX = 0xffff - 2;

export function withJpegExif(jpeg: Bytes, meta: EmbeddedRecipe): Bytes {
  if (jpeg[0] !== 0xff || jpeg[1] !== 0xd8) {
    return jpeg;
  }
  let tiff = buildExif(meta);
  if (tiff && tiff.length + EXIF_HEADER.length > JPEG_SEGMENT_MAX) {
    tiff = buildExif({ parameters: meta.parameters });
  }
  if (tiff && tiff.length + EXIF_HEADER.length > JPEG_SEGMENT_MAX) {
    tiff = null;
  }
  const kept: Uint8Array[] = [];
  let insertAt = 2;
  let at = 2;
  while (at + 4 <= jpeg.length && jpeg[at] === 0xff) {
    const marker = jpeg[at + 1];
    if (marker === 0xda || marker < 0xe0 || marker > 0xef) {
      break;
    }
    const end = at + 2 + ((jpeg[at + 2] << 8) | jpeg[at + 3]);
    const isExif =
      marker === 0xe1 && EXIF_HEADER.every((b, i) => jpeg[at + 4 + i] === b);
    if (!isExif) kept.push(jpeg.subarray(at, end));
    if (marker === 0xe0 && insertAt === at) insertAt = end;
    at = end;
  }
  const head = jpeg.subarray(0, 2);
  const app0 = insertAt > 2 ? [kept.shift() as Uint8Array] : [];
  if (!tiff) {
    return concat([head, ...app0, ...kept, jpeg.subarray(at)]);
  }
  const length = 2 + EXIF_HEADER.length + tiff.length;
  const segment = concat([
    new Uint8Array([0xff, 0xe1, length >> 8, length & 0xff, ...EXIF_HEADER]),
    tiff,
  ]);
  return concat([head, ...app0, segment, ...kept, jpeg.subarray(at)]);
}

function riffChunks(webp: Uint8Array): Chunk[] | null {
  if (
    webp.length < 12 ||
    ascii(webp, 0, 4) !== "RIFF" ||
    ascii(webp, 8, 12) !== "WEBP"
  ) {
    return null;
  }
  const view = new DataView(webp.buffer, webp.byteOffset, webp.byteLength);
  const chunks: Chunk[] = [];
  let at = 12;
  while (at + 8 <= webp.length) {
    const size = view.getUint32(at + 4, true);
    const end = at + 8 + size + (size & 1);
    if (at + 8 + size > webp.length) {
      return null;
    }
    chunks.push({
      type: ascii(webp, at, at + 4),
      start: at,
      end: Math.min(end, webp.length),
      data: at + 8,
    });
    at = end;
  }
  return chunks;
}

function riffChunk(type: string, payload: Uint8Array): Uint8Array {
  const out = new Uint8Array(8 + payload.length + (payload.length & 1));
  out.set([...type].map((c) => c.charCodeAt(0)));
  new DataView(out.buffer).setUint32(4, payload.length, true);
  out.set(payload, 8);
  return out;
}

export function withWebpExif(
  webp: Bytes,
  meta: EmbeddedRecipe,
  width: number,
  height: number,
): Bytes {
  const chunks = riffChunks(webp);
  const tiff = buildExif(meta);
  if (!chunks || chunks.length === 0 || !tiff) {
    return webp;
  }
  const body = chunks.filter((c) => c.type !== "EXIF" && c.type !== "VP8X");
  let vp8x: Uint8Array;
  const existing = chunks.find((c) => c.type === "VP8X");
  if (existing) {
    vp8x = webp.slice(existing.start, existing.end);
    vp8x[8] |= 0x08;
  } else {
    const payload = new Uint8Array(10);
    const lossless = body.find((c) => c.type === "VP8L");
    // VP8L header: signature byte, 14+14 size bits, then alpha_is_used.
    const alpha = lossless ? (webp[lossless.data + 4] >> 4) & 1 : 0;
    payload[0] = 0x08 | (alpha ? 0x10 : 0);
    const w = width - 1;
    const h = height - 1;
    payload.set(
      [
        w & 0xff,
        (w >> 8) & 0xff,
        (w >> 16) & 0xff,
        h & 0xff,
        (h >> 8) & 0xff,
        (h >> 16) & 0xff,
      ],
      4,
    );
    vp8x = riffChunk("VP8X", payload);
  }
  const parts = [
    vp8x,
    ...body.map((c) => webp.subarray(c.start, c.end)),
    riffChunk("EXIF", tiff),
  ];
  const size = 4 + parts.reduce((n, p) => n + p.length, 0);
  const header = new Uint8Array(12);
  header.set([0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x57, 0x45, 0x42, 0x50]);
  new DataView(header.buffer).setUint32(4, size, true);
  return concat([header, ...parts]);
}

function readTiff(tiff: Uint8Array): EmbeddedRecipe {
  if (tiff.length < 8) {
    return {};
  }
  const little = tiff[0] === 0x49;
  const view = new DataView(tiff.buffer, tiff.byteOffset, tiff.byteLength);
  const u16 = (at: number) => view.getUint16(at, little);
  const u32 = (at: number) => view.getUint32(at, little);
  const entries = (at: number) => {
    const out = new Map<number, Uint8Array>();
    if (at + 2 > tiff.length) return out;
    const n = u16(at);
    for (let i = 0; i < n; i++) {
      const slot = at + 2 + i * 12;
      if (slot + 12 > tiff.length) break;
      const type = u16(slot + 2);
      const count = u32(slot + 4);
      const unit = type === 3 ? 2 : type === LONG ? 4 : 1;
      const len = count * unit;
      const start = len <= 4 ? slot + 8 : u32(slot + 8);
      if (start + len <= tiff.length)
        out.set(u16(slot), tiff.subarray(start, start + len));
    }
    return out;
  };
  const ifd0 = entries(u32(4));
  const out: EmbeddedRecipe = {};
  const model = ifd0.get(0x0110);
  if (model) {
    const text = new TextDecoder().decode(model).replace(/\0+$/, "");
    if (text.startsWith(COMFY_EXIF_PREFIX)) {
      out.comfyPrompt = text.slice(COMFY_EXIF_PREFIX.length);
    }
  }
  const pointer = ifd0.get(0x8769);
  if (!pointer || pointer.length < 4) {
    return out;
  }
  const exif = entries(
    new DataView(pointer.buffer, pointer.byteOffset, 4).getUint32(0, little),
  );
  const comment = exif.get(0x9286);
  if (comment && comment.length > 8) {
    const prefix = ascii(comment, 0, 8);
    const body = comment.subarray(8);
    if (prefix === "UNICODE\0") {
      const cv = new DataView(body.buffer, body.byteOffset, body.byteLength);
      // UTF-16 order: BOM, else ASCII zero bytes across the whole text, else TIFF order.
      let start = 0;
      let be: boolean;
      if (body[0] === 0xfe && body[1] === 0xff) {
        be = true;
        start = 2;
      } else if (body[0] === 0xff && body[1] === 0xfe) {
        be = false;
        start = 2;
      } else {
        let evenZeros = 0;
        let oddZeros = 0;
        for (let i = 0; i + 1 < body.length; i += 2) {
          if (body[i] === 0 && body[i + 1] !== 0) evenZeros++;
          else if (body[i + 1] === 0 && body[i] !== 0) oddZeros++;
        }
        be = evenZeros === oddZeros ? !little : evenZeros > oddZeros;
      }
      let s = "";
      for (let i = start; i + 1 < body.length; i += 2)
        s += String.fromCharCode(cv.getUint16(i, !be));
      out.parameters = s.replace(/\0+$/, "");
    } else {
      out.parameters = new TextDecoder().decode(body).replace(/\0+$/, "");
    }
  }
  const note = exif.get(0x927c);
  if (note && ascii(note, 0, MAKER_NOTE_PREFIX.length) === MAKER_NOTE_PREFIX) {
    out.recipe = new TextDecoder().decode(
      note.subarray(MAKER_NOTE_PREFIX.length),
    );
  }
  return out;
}

function jpegTiff(jpeg: Uint8Array): Uint8Array | null {
  let at = 2;
  while (at + 4 <= jpeg.length && jpeg[at] === 0xff) {
    const marker = jpeg[at + 1];
    if (marker === 0xda) break;
    const end = at + 2 + ((jpeg[at + 2] << 8) | jpeg[at + 3]);
    if (
      marker === 0xe1 &&
      EXIF_HEADER.every((b, i) => jpeg[at + 4 + i] === b)
    ) {
      return jpeg.subarray(
        at + 4 + EXIF_HEADER.length,
        Math.min(end, jpeg.length),
      );
    }
    at = end;
  }
  return null;
}

function webpTiff(webp: Uint8Array): Uint8Array | null {
  const chunk = riffChunks(webp)?.find((c) => c.type === "EXIF");
  if (!chunk) return null;
  const size = new DataView(webp.buffer, webp.byteOffset).getUint32(
    chunk.start + 4,
    true,
  );
  const data = webp.subarray(chunk.data, chunk.data + size);
  return EXIF_HEADER.every((b, i) => data[i] === b)
    ? data.subarray(EXIF_HEADER.length)
    : data;
}

export function readEmbeddedRecipe(bytes: Uint8Array): EmbeddedRecipe {
  if (isPng(bytes)) {
    return pngRecipe(bytes);
  }
  const tiff =
    bytes[0] === 0xff && bytes[1] === 0xd8 ? jpegTiff(bytes) : webpTiff(bytes);
  return tiff ? readTiff(tiff) : {};
}

/** Untrusted file data: fields but prompt stay unknown until recipeSettings checks them. */
export interface ImportedRecipe {
  prompt: string;
  [key: string]: unknown;
}

const SIZE = /^(\d+)\s*x\s*(\d+)$/i;
const A1111_KEY = /^([A-Za-z][\w \-/]*):\s*/;
const labelId = (labels: Record<string, string>, label: string) =>
  Object.keys(labels).find((id) => labels[id] === label) ?? label;

function jsonEnd(line: string, at: number): number {
  let depth = 0;
  let inString = false;
  for (let i = at; i < line.length; i++) {
    const c = line[i];
    if (inString) {
      if (c === "\\") i++;
      else if (c === '"') inString = false;
    } else if (c === '"') inString = true;
    else if (c === "{" || c === "[") depth++;
    else if (c === "}" || c === "]") {
      depth--;
      if (depth === 0) return i + 1;
    }
  }
  return -1;
}

export function a1111Fields(line: string): Array<[string, string]> {
  const out: Array<[string, string]> = [];
  let i = 0;
  while (i < line.length) {
    while (i < line.length && (line[i] === "," || /\s/.test(line[i]))) i++;
    if (i >= line.length) break;
    const key = A1111_KEY.exec(line.slice(i));
    if (!key) {
      const comma = line.indexOf(",", i);
      if (comma < 0) break;
      i = comma + 1;
      continue;
    }
    i += key[0].length;
    let value: string;
    if (line[i] === '"') {
      let j = i + 1;
      while (j < line.length && line[j] !== '"') j += line[j] === "\\" ? 2 : 1;
      const raw = line.slice(i, Math.min(j + 1, line.length));
      try {
        value = JSON.parse(raw) as string;
      } catch {
        value = raw.replace(/^"|"$/g, "");
      }
      i = j + 1;
    } else {
      const close = line[i] === "{" || line[i] === "[" ? jsonEnd(line, i) : -1;
      const comma = line.indexOf(",", i);
      const stop = close > 0 ? close : comma < 0 ? line.length : comma;
      value = line.slice(i, stop);
      i = stop;
    }
    out.push([key[1].trim(), value.trim()]);
  }
  return out;
}

export const A1111_INFO_KEYS: ReadonlySet<string> = new Set([
  "model hash",
  "vae hash",
  "lora hashes",
  "hashes",
  "version",
  "user",
  "civitai resources",
  "civitai metadata",
  "created date",
  "init image hash",
]);
const CFG_RESCALE_KEYS = new Set([
  "cfg rescale",
  "cfg rescale phi",
  "rescalecfg",
  "rescale cfg",
  "cfg rescale multiplier",
  "cfgrescale",
  "latent_modifier_rescale_cfg_phi",
]);
// A1111 strips these tags from the prompt (modules/extra_networks.py:175).
const EXTRA_NETWORK = /<(lora|lyco|locon|loha|lokr|hypernet):([^>]+)>/gi;

export interface LoraTag {
  name: string;
  weight: number;
  // Set when U-Net and text-encoder multipliers differ; Studio has one weight.
  unet_weight?: number;
  dyn_dim?: number;
}

function loraTag(body: string): LoraTag | null {
  const positional: string[] = [];
  const named: Record<string, string> = {};
  for (const item of body.split(":")) {
    const eq = item.indexOf("=");
    if (eq > 0) named[item.slice(0, eq).trim()] = item.slice(eq + 1).trim();
    else positional.push(item.trim());
  }
  const name = positional[0];
  if (!name) return null;
  const te = Number(named.te ?? positional[1] ?? 1);
  const weight = Number.isFinite(te) ? te : 1;
  const unet = Number(named.unet ?? positional[2] ?? weight);
  const tag: LoraTag =
    Number.isFinite(unet) && unet !== weight
      ? { name, weight, unet_weight: unet }
      : { name, weight };
  const dyn = Number(named.dyn ?? positional[3]);
  if (Number.isInteger(dyn) && dyn > 0) tag.dyn_dim = dyn;
  return tag;
}

export function extractExtraNetworks(prompt: string): {
  prompt: string;
  loras: LoraTag[];
  other: string[];
} {
  const loras: LoraTag[] = [];
  const other: string[] = [];
  let found = false;
  const stripped = prompt.replace(
    EXTRA_NETWORK,
    (tag, kind: string, body: string) => {
      found = true;
      const lower = kind.toLowerCase();
      const parsed = lower === "hypernet" ? null : loraTag(body);
      if (parsed) loras.push(parsed);
      else other.push(tag);
      return "";
    },
  );
  if (!found) return { prompt, loras, other };
  const tidy = stripped
    .split("\n")
    .map((line) =>
      line
        .replace(/[ \t]{2,}/g, " ")
        .replace(/\s*,(\s*,)+/g, ",")
        .replace(/^[\s,]+|[\s,]+$/g, ""),
    )
    .join("\n")
    .trim();
  return { prompt: tidy, loras, other };
}

const numberOf = (value: string): number | undefined => {
  const n = Number(value);
  return value !== "" && Number.isFinite(n) ? n : undefined;
};

const SETTINGS_KEYS = new Set([
  "steps",
  "sampler",
  "cfg scale",
  "seed",
  "size",
  "schedule type",
]);

// A known key is required so a prompt line like "style: a, mood: b, light: c" stays a prompt.
function isSettingsLine(
  line: string,
  fields: Array<[string, string]>,
): boolean {
  return (
    /(^|,\s*)Steps:\s*\d+/.test(line) ||
    (fields.length >= 3 &&
      fields.some(([k]) => SETTINGS_KEYS.has(k.toLowerCase())))
  );
}

export function pastedParameters(text: string): ImportedRecipe | null {
  const trimmed = text.trim();
  // A dynamic prompt ({red|blue} car) also starts with "{", so failed JSON falls through.
  const json = trimmed.startsWith("{") ? recipeJson(trimmed) : null;
  if (json) return json;
  const last = trimmed.replace(/\r\n?/g, "\n").split("\n").pop() ?? "";
  return isSettingsLine(last, a1111Fields(last))
    ? parseA1111Parameters(trimmed)
    : null;
}

export function isGenerationParametersPaste(text: string): boolean {
  const last = text.trim().replace(/\r\n?/g, "\n").split("\n").pop() ?? "";
  const keys = new Set(a1111Fields(last).map(([k]) => k.toLowerCase()));
  return (
    /(^|,\s*)Steps:\s*\d+/.test(last) &&
    (keys.has("seed") || keys.has("sampler") || keys.has("cfg scale")) &&
    pastedParameters(text) !== null
  );
}

export function promptEmphasisGroups(text: string): string[] {
  const groups: string[] = [];
  const open: Array<{ ch: string; at: number }> = [];
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === "\\") {
      i++;
      continue;
    }
    if (ch === "(" || ch === "[") open.push({ ch, at: i });
    else if ((ch === ")" || ch === "]") && open.length > 0) {
      const top = open[open.length - 1];
      if ((ch === ")") !== (top.ch === "(")) continue;
      open.pop();
      if (open.length === 0) groups.push(text.slice(top.at, i + 1));
    }
  }
  return groups;
}

export function parseA1111Parameters(text: string): ImportedRecipe | null {
  const lines = text.replace(/\r\n?/g, "\n").trim().split("\n");
  if (lines.length === 0) {
    return null;
  }
  const last = lines[lines.length - 1];
  const fields = a1111Fields(last);
  const hasSettings = isSettingsLine(last, fields);
  if (hasSettings) lines.pop();
  const negativeAt = lines.findIndex((l) => l.startsWith("Negative prompt:"));
  const promptLines = negativeAt >= 0 ? lines.slice(0, negativeAt) : lines;
  const negative =
    negativeAt >= 0
      ? lines
          .slice(negativeAt)
          .join("\n")
          .replace(/^Negative prompt:\s*/, "")
      : null;
  const networks = extractExtraNetworks(promptLines.join("\n").trim());
  const out: ImportedRecipe = {
    prompt: networks.prompt,
    negative_prompt: negative,
  };
  if (networks.loras.length > 0) out.lora_tags = networks.loras;
  const emphasis = [
    ...promptEmphasisGroups(networks.prompt),
    ...promptEmphasisGroups(negative ?? ""),
  ];
  if (emphasis.length > 0) out.prompt_emphasis = emphasis;
  // A1111 reads \( \) \[ \] as literal; an engine without its parser keeps the backslash.
  const escaped = [
    ...new Set(`${networks.prompt}\n${negative ?? ""}`.match(/\\[()[\]]/g) ?? []),
  ];
  if (escaped.length > 0) out.prompt_escaped_brackets = escaped;
  const notApplied: string[] = networks.other.slice();
  const hires: Record<string, string> = {};
  const adetailer: Record<string, string> = {};
  const adetailerLabels: Record<string, string> = {};
  let legacySchedule: string | undefined;
  for (const [label, value] of hasSettings ? fields : []) {
    const key = label.toLowerCase();
    const n = numberOf(value);
    if (key === "steps" && n !== undefined && Number.isInteger(n))
      out.steps = n;
    else if (key === "cfg scale" && n !== undefined) out.guidance = n;
    else if (key === "seed" && n !== undefined && Number.isSafeInteger(n))
      out.seed = n;
    else if (key === "model" && value) out.model = value;
    else if (key === "denoising strength" && n !== undefined) out.strength = n;
    // A1111 numbering (1 = last layer); infotext omits it at 1.
    else if (key === "clip skip" && n !== undefined && Number.isInteger(n))
      out.clip_skip = n;
    else if (CFG_RESCALE_KEYS.has(key) && n !== undefined) out.cfg_rescale = n;
    else if (
      key === "variation seed" &&
      n !== undefined &&
      Number.isSafeInteger(n)
    )
      out.variation_seed = n;
    else if (key === "variation seed strength" && n !== undefined)
      out.variation_strength = n;
    else if (key === "mask blur" && n !== undefined) out.mask_blur = n;
    else if (key === "inpaint area")
      out.inpaint_only_masked = /only masked/i.test(value);
    else if (
      (key === "masked area padding" || key === "only masked padding") &&
      n !== undefined
    )
      out.inpaint_padding = n;
    else if (key === "ti hashes") {
      const names: string[] = [];
      for (const item of value.split(",")) {
        const name = item.slice(0, item.lastIndexOf(":") > 0 ? item.lastIndexOf(":") : undefined).trim();
        if (name) names.push(name);
      }
      if (names.length > 0) out.textual_inversions = names;
    }
    else if (key === "shift" && n !== undefined) out.shift = n;
    else if (key === "loras" && value) {
      // An entry whose id has a comma or quote is CSV-quoted, with "" for a quote.
      const items = [...value.matchAll(/\s*(?:"((?:[^"]|"")*)"|([^,]+))\s*(?:,|$)/g)].map((m) =>
        m[1] !== undefined ? m[1].replace(/""/g, '"') : (m[2] ?? "").trim(),
      );
      const loras = items.flatMap((item) => {
        const at = item.lastIndexOf(":");
        return at > 0 ? [`${item.slice(0, at).trim()}:${item.slice(at + 1).trim()}`] : [];
      });
      if (loras.length > 0) out.loras = loras;
    } else if (key === "prompt enhancement" && value.toLowerCase() === "off") out.prompt_enhancement = "off";
    else if (key === "base shift" && n !== undefined) out.base_shift = n;
    else if (key === "max shift" && n !== undefined) out.max_shift = n;
    else if (key === "fast cfg" && n !== undefined) out.cfg_interval_end = n;
    // Emphasis "Original" matches Studio's encoding; "None" means prompt weighting off.
    else if (key === "emphasis") {
      if (value.toLowerCase() === "none") out.prompt_weighting = false;
      else if (value && value.toLowerCase() !== "original")
        notApplied.push(`${label}: ${value}`);
    } else if (key.startsWith("hires")) hires[label] = value;
    else if (key.startsWith("adetailer ")) {
      adetailer[key] = value;
      adetailerLabels[key] = label;
    }
    else if (key === "sampler") {
      out.sampler = labelId(SAMPLER_LABELS, value);
      // Before A1111 1.9 the schedule was a sampler name suffix: DPM++ 2M Karras.
      const suffix = Object.keys(SCHEDULE_LABELS).find(
        (id) => id !== "automatic" && value.endsWith(` ${SCHEDULE_LABELS[id]}`),
      );
      if (out.sampler === value && suffix) {
        out.sampler = labelId(
          SAMPLER_LABELS,
          value.slice(0, -SCHEDULE_LABELS[suffix].length - 1),
        );
        legacySchedule = suffix;
      }
    } else if (key === "schedule type")
      out.schedule_type = labelId(SCHEDULE_LABELS, value);
    else if (key === "size") {
      const size = SIZE.exec(value);
      if (size) {
        out.width = Number(size[1]);
        out.height = Number(size[2]);
      }
    } else if (!A1111_INFO_KEYS.has(key) && value)
      notApplied.push(`${label}: ${value}`);
  }
  out.schedule_type ??= legacySchedule;
  const hadHires = Object.keys(hires).length > 0;
  // Maps Hires upscale and related keys; what stays in `hires` is reported as not applied.
  if (hadHires) Object.assign(out, parseHiresInfotext(hires, typeof out.strength === "number" ? out.strength : undefined, { width: out.width, height: out.height }));
  const hiresKeys = Object.keys(hires);
  if (hiresKeys.length > 0) out.hires = hires;
  const detailer = detailerFromInfotext(adetailer);
  if (detailer) out.detailer = detailer;
  for (const key of detailerInfotextNotApplied(adetailer))
    notApplied.push(`${adetailerLabels[key]}: ${adetailer[key]}`);
  // txt2img hires fix also writes a denoising strength; without hires it means img2img or inpaint.
  if (out.strength !== undefined) {
    if (hadHires) delete out.strength;
    else
      out.workflow ??=
        out.mask_blur !== undefined ||
        out.inpaint_only_masked !== undefined ||
        out.inpaint_padding !== undefined
          ? "inpaint"
          : "img2img";
  }
  if (notApplied.length > 0) out.parameters_not_applied = notApplied;
  return out.prompt || hasSettings ? out : null;
}

function recipeJson(text: string | undefined): ImportedRecipe | null {
  if (!text) {
    return null;
  }
  try {
    const parsed: unknown = JSON.parse(text);
    if (
      typeof parsed !== "object" ||
      parsed === null ||
      Array.isArray(parsed)
    ) {
      return null;
    }
    const r = parsed as Record<string, unknown>;
    return typeof r.prompt === "string" ? (r as ImportedRecipe) : null;
  } catch {
    return null;
  }
}

export function importedRecipe(
  embedded: EmbeddedRecipe,
  family?: string | null,
): ImportedRecipe | null {
  return (
    recipeJson(embedded.recipe) ??
    (embedded.parameters ? parseA1111Parameters(embedded.parameters) : null) ??
    (embedded.comfyPrompt ? parseComfyPrompt(embedded.comfyPrompt, family) : null)
  );
}

export interface RecipeDefaults {
  width: number;
  height: number;
  steps: number;
  guidance: number;
}

export interface RestorableRecipe {
  prompt: string;
  negative_prompt: string | null;
  width: number;
  height: number;
  steps: number;
  guidance: number;
  seed: number | null;
  batch_seed: number | null;
  batch_size: number;
  batch_index: number;
  model: string | null;
  workflow?: string;
  extend_canvas?: ExtendCanvas;
  loras: string[];
  draft?: DraftSpec;
  strength?: number;
  upscale?: number;
  reference_image_count?: number;
  reference_resolution?: number;
  localized_edit?: string | null;
  model_kind?: string;
  provider_id?: string;
  provider_type?: string;
  connection_options?: Record<string, string>;
  edit_match_source?: boolean;
  snapback?: boolean;
  sampler?: string;
  schedule_type?: string;
  // SDXL controls; absent means off, except prompt_weighting (absent means on).
  prompt_weighting?: boolean;
  clip_skip?: number;
  cfg_rescale?: number;
  variation_seed?: number;
  variation_strength?: number;
  shift?: number;
  base_shift?: number;
  max_shift?: number;
  cfg_interval_end?: number;
  enhanced_prompt?: string | null;
  prompt_enhancement?: "applied" | "off" | "unavailable" | "failed" | null;
  mask_blur?: number;
  inpaint_only_masked?: boolean;
  inpaint_padding?: number;
  detailer?: DetailerRecord | null;
  upscale_model?: string | null;
  hires_scale?: number;
  hires_denoise?: number;
  hires_steps?: number;
  hires_upscaler?: string;
  hires_guidance?: number;
  hires_base_width?: number;
  hires_base_height?: number;
}

export const APPLIED_RECIPE_KEYS = [
  "prompt",
  "negative_prompt",
  "width",
  "height",
  "steps",
  "guidance",
  "seed",
  "batch_seed",
  "batch_size",
  "batch_index",
  "draft",
  "loras",
  "workflow",
  "extend_canvas",
  "strength",
  "upscale",
  "reference_image_count",
  "reference_resolution",
  "localized_edit",
  "connection_options",
  "provider_id",
  "edit_match_source",
  "snapback",
  "sampler",
  "schedule_type",
  "clip_skip",
  "cfg_rescale",
  "variation_seed",
  "variation_strength",
  "shift",
  "base_shift",
  "max_shift",
  "cfg_interval_end",
  "enhanced_prompt",
  "prompt_enhancement",
  "mask_blur",
  "inpaint_only_masked",
  "inpaint_padding",
  "detailer",
  "upscale_model",
  "hires_scale",
  "hires_denoise",
  "hires_steps",
  "hires_upscaler",
  "hires_guidance",
  "hires_base_width",
  "hires_base_height",
  "xy_grid",
] as const;

export const INFO_RECIPE_KEYS = [
  "model",
  "model_kind",
  "provider_name",
  "provider_type",
  "sources",
  "gguf_filename",
  "transformer_quant",
  "text_encoder_quant",
  "memory_mode",
  "offload_policy",
  "denoiser_offload",
  "speed_mode",
  "attention_backend",
  "transformer_cache",
  "cpu_offload",
  "baked_loras",
  "controlnet",
  "controlnet_guidance",
  "created_at",
  "generation_seconds",
  "generation_count",
  "warmup_render",
  "coalesced_batch_size",
  "coalesced_index",
  "engine",
  "generator",
  "schema_version",
  "prompt_weighting",
  "embeddings",
] as const;

/** Matches RECIPE_SCHEMA_VERSION in core/inference/image_gallery.py. */
export const RECIPE_SCHEMA_VERSION = 1;

export const PENDING_RECIPE_KEYS = [
  "hires",
  "lora_tags",
  "prompt_emphasis",
  "prompt_escaped_brackets",
  "textual_inversions",
  "parameters_not_applied",
] as const;

const KNOWN_RECIPE_KEYS = new Set<string>([
  ...APPLIED_RECIPE_KEYS,
  ...INFO_RECIPE_KEYS,
  ...PENDING_RECIPE_KEYS,
]);

export function unknownRecipeKeys(r: ImportedRecipe): string[] {
  return Object.keys(r).filter((key) => {
    if (KNOWN_RECIPE_KEYS.has(key)) {
      return false;
    }
    const v = r[key];
    return !(
      v === null ||
      v === undefined ||
      v === "" ||
      (Array.isArray(v) && v.length === 0)
    );
  });
}

// The steps bound matches STEPS_REQUEST_MAX in image-generation-defaults.
const RECIPE_BOUNDS = {
  steps: { lo: 1, hi: 100, label: "Steps", integer: true },
  guidance: { lo: 0, hi: 20, label: "CFG scale", integer: false },
  batch_size: { lo: 1, hi: 32, label: "batch size", integer: true },
  strength: { lo: 0, hi: 1, label: "denoising strength", integer: false },
  mask_blur: { lo: 0, hi: 64, label: "Mask blur", integer: true },
  inpaint_padding: { lo: 0, hi: 256, label: "masked area padding", integer: true },
} as const;
const bounded = (r: ImportedRecipe, key: keyof typeof RECIPE_BOUNDS): number | undefined => {
  const b = RECIPE_BOUNDS[key];
  return clamp(b.integer ? int(r[key]) : num(r[key]), b.lo, b.hi);
};

/** parsesEmphasis: the engine parses A1111 attention; readsEscapes: it reads `\(` as `(`. */
export function importNotApplied(
  r: ImportedRecipe,
  family?: string | null,
  parsesEmphasis = false,
  sdControls?: SdControlsCapability | null,
  readsEscapes = parsesEmphasis,
): string[] {
  const out: string[] = [];
  const literal = literalPromptNotApplied(r, parsesEmphasis, sdControls);
  if (literal) out.push(literal);
  // With weighting off, brackets and escapes are read as typed.
  if (sdControls?.prompt_weighting || r.prompt_weighting === false) parsesEmphasis = true;
  if (!parsesEmphasis && Array.isArray(r.prompt_emphasis) && r.prompt_emphasis.length > 0) {
    const groups = r.prompt_emphasis.filter((g): g is string => typeof g === "string");
    const shown = groups.slice(0, 3).join(", ") + (groups.length > 3 ? ", ..." : "");
    out.push(`prompt emphasis (${shown}) is passed as plain text`);
  } else if (!parsesEmphasis && r.prompt_weighting) out.push("prompt weighting");
  if (
    !parsesEmphasis &&
    !readsEscapes &&
    Array.isArray(r.prompt_escaped_brackets) &&
    r.prompt_escaped_brackets.length > 0
  ) {
    const tokens = r.prompt_escaped_brackets.filter((t): t is string => typeof t === "string");
    out.push(`escaped brackets (${tokens.join(" ")}) are passed with their backslashes`);
  }
  for (const key of Object.keys(RECIPE_BOUNDS) as (keyof typeof RECIPE_BOUNDS)[]) {
    const b = RECIPE_BOUNDS[key];
    const raw = b.integer ? int(r[key]) : num(r[key]);
    const sent = bounded(r, key);
    if (raw !== undefined && sent !== raw)
      out.push(`${b.label} ${raw} (clamped to ${sent})`);
  }
  const clipSkip = num(r.clip_skip);
  // SDXL already encodes the penultimate layer, so its Clip skip 1 and 2 need nothing.
  const clipMax = sdControls?.clip_skip?.max;
  if (clipSkip !== undefined && clipSkip > (family === "sdxl" ? 2 : 1)) {
    if (clipMax === undefined) out.push(`Clip skip ${clipSkip}`);
    else if (clipSkip > clipMax) out.push(`Clip skip ${clipSkip} (clamped to ${clipMax})`);
  }
  const rescale = num(r.cfg_rescale);
  if (rescale !== undefined && rescale !== 0) {
    // recipeSettings clamps to the request's [0, 1], the request to the model's max.
    const hi = sdControls?.cfg_rescale ? Math.min(1, sdControls.cfg_rescale.max) : undefined;
    const sent = hi === undefined ? undefined : clamp(rescale, 0, hi);
    if (sent === undefined) out.push(`CFG rescale ${rescale}`);
    else if (sent !== rescale) out.push(`CFG rescale ${rescale} (clamped to ${sent})`);
  }
  const variation = num(r.variation_seed);
  const variationStrength = num(r.variation_strength);
  if (variationApplies(r, sdControls)) {
  } else if (variation !== undefined && variationStrength !== 0) {
    out.push(
      `variation seed ${variation}${variationStrength !== undefined ? ` (strength ${variationStrength})` : ""}`,
    );
  } else if (variation === undefined && variationStrength !== undefined && variationStrength !== 0) {
    // A strength with no seed still varies the image in A1111, which draws a random seed.
    out.push(`variation strength ${variationStrength}`);
  }
  if (r.hires && typeof r.hires === "object" && !Array.isArray(r.hires)) {
    const parts = Object.entries(r.hires as Record<string, unknown>)
      .filter(([, v]) => typeof v === "string" && v !== "")
      .map(([k, v]) => `${k}: ${String(v)}`);
    if (parts.length > 0) out.push(`hires fix (${parts.join(", ")})`);
  }
  if (Array.isArray(r.textual_inversions)) {
    for (const name of r.textual_inversions)
      if (typeof name === "string" && name) out.push(textualInversionLabel(name));
  }
  if (Array.isArray(r.parameters_not_applied)) {
    for (const item of r.parameters_not_applied)
      if (typeof item === "string") out.push(item);
  }
  return out;
}

// The endings with which an entry says itself why it was left out.
const OWN_REASON =
  / \((?:not installed|not available|add it by hand|load its model first|strength [^,()]+(?:, add|, load| for another)|named twice|ambiguous|clamped to|out of range|over the|model changed|joined from|could not be read|no text could be read|the (?:installed|native|latent)|this engine needs|load-time)[^]*\)$|(?: is passed as plain text| are passed with their backslashes)$/;

/** The text of the note. The model or build is only blamed when an entry gives no reason of its own. */
export function notAppliedNote(items: readonly string[], newer = false): string {
  const named = items.length > 0 ? [`Not applied: ${items.join(", ")}.`] : [];
  if (newer) named.push("It was made with a newer Unsloth; update to use every setting.");
  else if (!items.every((item) => OWN_REASON.test(item))) named.push("This model or build does not support them.");
  return named.join(" ");
}

export function literalPromptNotApplied(
  r: ImportedRecipe | { prompt_weighting?: boolean | null },
  parsesEmphasis: boolean,
  sdControls?: SdControlsCapability | null,
): string | null {
  return r.prompt_weighting === false && parsesEmphasis && !sdControls?.prompt_weighting
    ? "prompt weighting off (the native sd.cpp engine always reads (word:1.2) syntax for this model)"
    : null;
}

/** The backend refuses a variation seed for workflows that derive noise from a source image. */
export function variationApplies(
  r: ImportedRecipe,
  sdControls?: SdControlsCapability | null,
): boolean {
  const strength = num(r.variation_strength);
  if (!sdControls?.variation_seed || strength === undefined || strength <= 0) return false;
  // Out-of-bounds values would restore changed (random seed, clamped strength).
  const seed = num(r.variation_seed);
  if (strength > 1 || (seed !== undefined && !(Number.isInteger(seed) && seed >= 0 && seed < 2 ** 32))) return false;
  const workflow = typeof r.workflow === "string" ? r.workflow : undefined;
  return workflow === undefined || workflow === "txt2img" || workflow === "create" || workflow === "controlnet";
}

export function textualInversionLabel(name: string): string {
  return `textual inversion ${name}`;
}

export function newerRecipeSchema(r: ImportedRecipe): boolean {
  return (
    typeof r.schema_version === "number" &&
    r.schema_version > RECIPE_SCHEMA_VERSION
  );
}

const clamp = (
  n: number | undefined,
  lo: number,
  hi: number,
): number | undefined =>
  n === undefined ? undefined : Math.min(hi, Math.max(lo, n));
const num = (v: unknown): number | undefined =>
  typeof v === "number" && Number.isFinite(v) ? v : undefined;
const int = (v: unknown): number | undefined => {
  const n = num(v);
  return n !== undefined && Number.isSafeInteger(n) ? n : undefined;
};
const positive = (n: number | undefined): number | undefined =>
  n !== undefined && n > 0 ? n : undefined;
const seedOf = (v: unknown): number | null => {
  const n = int(v);
  return n !== undefined && n >= 0 ? n : null;
};
// Bounds follow the request's LoraSpec: id 1-512 chars, weight 0-2.
const loraOf = (v: unknown): string[] => {
  if (typeof v !== "string") return [];
  const at = v.lastIndexOf(":");
  const id = v.slice(0, at).trim();
  const weight = Number(v.slice(at + 1));
  if (at <= 0 || id.length > 512 || !Number.isFinite(weight)) return [];
  return [`${id}:${Math.min(2, Math.max(0, weight))}`];
};
// The request rejects a repeated id: the first entry wins.
const uniqueLoras = (loras: string[]): string[] => {
  const seen = new Set<string>();
  return loras.filter((l) => {
    const id = l.slice(0, l.lastIndexOf(":"));
    return !seen.has(id) && seen.add(id);
  });
};
const str = (v: unknown): string | undefined =>
  typeof v === "string" ? v : undefined;

export const MAX_LORAS = 8;

export function lorasOverLimit(r: ImportedRecipe): string[] {
  if (!Array.isArray(r.loras)) return [];
  return uniqueLoras(r.loras.flatMap(loraOf))
    .slice(MAX_LORAS)
    .map((l) => l.slice(0, l.lastIndexOf(":")));
}

function optionsOf(value: unknown): Record<string, string> | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const kept = Object.entries(value).filter((entry): entry is [string, string] => typeof entry[1] === "string");
  return kept.length > 0 ? Object.fromEntries(kept) : undefined;
}

function draftTarget(value: unknown): DraftSpec | undefined {
  if (!value || typeof value !== "object") return undefined;
  const raw = value as Record<string, unknown>;
  const width = int(raw.width);
  const height = int(raw.height);
  const steps = int(raw.steps);
  if (!width || width < 64 || width > 8192 || !height || height < 64 || height > 8192) return undefined;
  if (!steps || steps < 1 || steps > 100) return undefined;
  return { width, height, steps };
}

export function recipeSettings(
  r: ImportedRecipe,
  d: RecipeDefaults,
): RestorableRecipe {
  const cell = xyGridCellSize(r as Parameters<typeof xyGridCellSize>[0]);
  const width = cell?.width ?? int(r.width);
  const height = cell?.height ?? int(r.height);
  const batchSize = bounded(r, "batch_size") ?? 1;
  return {
    prompt: str(r.prompt) ?? "",
    negative_prompt: str(r.negative_prompt) ?? null,
    width: width && width > 0 ? width : d.width,
    height: height && height > 0 ? height : d.height,
    steps: bounded(r, "steps") ?? d.steps,
    guidance: bounded(r, "guidance") ?? d.guidance,
    seed: seedOf(r.seed),
    batch_seed: seedOf(r.batch_seed),
    batch_size: batchSize,
    draft: draftTarget(r.draft),
    batch_index: clamp(int(r.batch_index), 0, batchSize - 1) ?? 0,
    model: str(r.model) ?? null,
    workflow: str(r.workflow),
    extend_canvas: r.workflow === "outpaint" ? extendCanvasOf(r.extend_canvas) : undefined,
    loras: Array.isArray(r.loras)
      ? uniqueLoras(r.loras.flatMap(loraOf)).slice(0, MAX_LORAS)
      : [],
    // The request takes strength in (0, 1].
    strength: positive(bounded(r, "strength")),
    upscale: clamp(num(r.upscale), 1, 4),
    // The request caps reference images at 15.
    reference_image_count: clamp(int(r.reference_image_count), 0, 15),
    reference_resolution: clamp(int(r.reference_resolution), 256, 2048),
    localized_edit: str(r.localized_edit) ?? null,
    model_kind: r.model_kind === "connection" ? "connection" : undefined,
    provider_id: str(r.provider_id),
    provider_type: str(r.provider_type),
    connection_options: optionsOf(r.connection_options),
    edit_match_source: r.edit_match_source === true ? true : undefined,
    snapback: typeof r.snapback === "boolean" ? r.snapback : undefined,
    sampler: str(r.sampler),
    schedule_type: str(r.schedule_type),
    prompt_weighting: r.prompt_weighting === false ? false : undefined,
    clip_skip: clamp(int(r.clip_skip), 1, 12),
    cfg_rescale: clamp(num(r.cfg_rescale), 0, 1),
    variation_seed: (() => {
      const n = int(r.variation_seed);
      return n !== undefined && n >= 0 && n < 2 ** 32 ? n : undefined;
    })(),
    variation_strength: clamp(num(r.variation_strength), 0, 1),
    shift: (() => {
      const n = num(r.shift);
      return n !== undefined && n > 0 && n <= 100 ? n : undefined;
    })(),
    base_shift: clamp(num(r.base_shift), 0, 100),
    max_shift: clamp(num(r.max_shift), 0, 100),
    cfg_interval_end: (() => {
      const n = num(r.cfg_interval_end);
      return n !== undefined && n > 0 && n < 1 ? n : undefined;
    })(),
    enhanced_prompt: str(r.enhanced_prompt) ?? null,
    prompt_enhancement:
      r.prompt_enhancement === "applied" ||
      r.prompt_enhancement === "off" ||
      r.prompt_enhancement === "unavailable" ||
      r.prompt_enhancement === "failed"
        ? r.prompt_enhancement
        : null,
    mask_blur: bounded(r, "mask_blur"),
    inpaint_only_masked:
      typeof r.inpaint_only_masked === "boolean"
        ? r.inpaint_only_masked
        : undefined,
    inpaint_padding: bounded(r, "inpaint_padding"),
    detailer: detailerRecordOf(r.detailer),
    ...hiresRecipeFields(r),
  };
}

export function completeImport(
  recipe: ImportedRecipe,
  settings: RestorableRecipe,
  offers: (tool: "reference" | "edit") => boolean,
  shown: string,
  textIn: (workflow: string | undefined) => string,
): { settings: RestorableRecipe; missed: string[] } {
  const out = { ...settings };
  const missed: string[] = [];
  if (recipe.schema_version !== undefined) return { settings: out, missed };
  if (recipe.workflow === undefined && settings.reference_image_count !== undefined) {
    const tool = (["reference", "edit"] as const).find(offers);
    const pictures = settings.reference_image_count + 1;
    if (tool) out.workflow = tool;
    else missed.push(pictures > 1 ? `${pictures} reference pictures` : "reference picture");
  }
  if (!settings.prompt.trim()) {
    out.prompt = shown.trim() ? shown : textIn(out.workflow);
    missed.unshift("prompt (no text could be read, the text in the box is kept)");
  }
  return { settings: out, missed };
}

function hiresRecipeFields(r: ImportedRecipe): Partial<RestorableRecipe> {
  const out: Partial<RestorableRecipe> = {};
  const upscaleModel = str(r.upscale_model);
  if (upscaleModel) out.upscale_model = upscaleModel;
  const scale = clamp(num(r.hires_scale), 1, 4);
  if (scale === undefined) return out;
  out.hires_scale = scale;
  out.hires_denoise = clamp(num(r.hires_denoise), 0, 1);
  const steps = int(r.hires_steps);
  if (steps !== undefined && steps > 0) out.hires_steps = Math.min(steps, 100);
  const upscaler = str(r.hires_upscaler);
  if (upscaler) out.hires_upscaler = upscaler;
  const cfg = clamp(num(r.hires_guidance), 0, 20);
  if (cfg !== undefined) out.hires_guidance = cfg;
  const w = int(r.hires_base_width);
  const h = int(r.hires_base_height);
  if (w && h && w > 0 && h > 0) {
    out.hires_base_width = w;
    out.hires_base_height = h;
  }
  return out;
}

const LORA_EXTENSIONS = /\.(safetensors|gguf|ckpt|pt|bin)$/i;
const loraKey = (name: string) =>
  name
    .trim()
    .replace(LORA_EXTENSIONS, "")
    .split(/[\\/:]/)
    .pop()
    ?.toLowerCase() ?? "";

const loraPathKey = (name: string) =>
  name
    .trim()
    .replace(LORA_EXTENSIONS, "")
    .replace(/\\/g, "/")
    .replace(/^\.\//, "")
    .toLowerCase();

export function matchLoraTags(
  tags: unknown,
  available: readonly { id: string; display_name: string; source?: string }[],
): { loras: string[]; unmatched: string[]; notes: string[] } {
  const loras: string[] = [];
  const unmatched: string[] = [];
  const notes: string[] = [];
  if (!Array.isArray(tags)) return { loras, unmatched, notes };
  const local = available.filter(
    (a) => a.source === undefined || a.source === "local",
  );
  for (const tag of tags as unknown[]) {
    if (!tag || typeof tag !== "object") continue;
    const { name, weight, unet_weight, dyn_dim } = tag as Partial<LoraTag>;
    if (typeof name !== "string" || typeof weight !== "number") continue;
    const path = loraPathKey(name);
    const key = loraKey(name);
    // An exact id path decides; a display name or bare stem must match one adapter only.
    const byId = local.filter((a) => loraPathKey(a.id) === path);
    const candidates =
      byId.length > 0
        ? byId
        : local.filter(
            (a) =>
              loraPathKey(a.display_name) === path ||
              loraKey(a.id) === key ||
              loraKey(a.display_name) === key,
          );
    if (candidates.length > 1) {
      notes.push(`LoRA ${name} (ambiguous: ${candidates.length} adapters named ${key})`);
      continue;
    }
    const hit = candidates[0];
    if (!hit) {
      unmatched.push(name);
      continue;
    }
    if (loras.some((l) => l.slice(0, l.lastIndexOf(":")) === hit.id)) {
      notes.push(`LoRA ${name} (named twice, weight ${weight} left out)`);
      continue;
    }
    const w = Math.min(2, Math.max(0, weight));
    loras.push(`${hit.id}:${w}`);
    if (w !== weight)
      notes.push(`LoRA ${name} weight ${weight} (clamped to ${w})`);
    if (typeof unet_weight === "number")
      notes.push(`LoRA ${name} U-Net weight ${unet_weight}`);
    if (typeof dyn_dim === "number")
      notes.push(`LoRA ${name} dynamic dim ${dyn_dim}`);
  }
  return { loras, unmatched, notes };
}

export function loraTagNames(tags: unknown): string[] {
  if (!Array.isArray(tags)) return [];
  return (tags as unknown[])
    .map((t) => (t && typeof t === "object" ? (t as Partial<LoraTag>).name : undefined))
    .filter((n): n is string => typeof n === "string");
}

/** Without a loaded catalog, fetch all so installed adapters aren't reported missing. */
export async function matchLoraTagsForImport<
  T extends { id: string; display_name: string; source?: string },
>(
  tags: unknown,
  catalogLoaded: boolean,
  loaded: readonly T[],
  fetchAll: () => Promise<readonly T[]>,
): Promise<{ loras: string[]; unmatched: string[]; notes: string[] }> {
  if (catalogLoaded || !Array.isArray(tags) || tags.length === 0)
    return matchLoraTags(tags, loaded);
  try {
    return matchLoraTags(tags, await fetchAll());
  } catch {
    return {
      loras: [],
      unmatched: [],
      notes: loraTagNames(tags).map((n) => `LoRA ${n} (the installed LoRAs could not be listed)`),
    };
  }
}

type ComfyGraph = Record<
  string,
  { class_type?: unknown; inputs?: Record<string, unknown> }
>;

const COMFY_SAMPLERS = new Set([
  "KSampler",
  "KSamplerAdvanced",
  "SamplerCustomAdvanced",
]);
const COMFY_MODEL_INPUTS = ["ckpt_name", "unet_name", "model_name"];
const COMFY_TEXT_INPUTS = [
  "text",
  "text_g",
  "t5xxl",
  "clip_g",
  "clip_l",
  "text_l",
  "mt5xl",
  "bert",
];
const COMFY_PROMPT_INPUTS = [...COMFY_TEXT_INPUTS, "prompt"];
const COMFY_TEXT_CARRIERS = new Set(["text", "string", "value", "prompt", "source"]);
const COMFY_SAMPLER_IDS: Record<string, string> = {
  euler: "euler",
  euler_ancestral: "euler_a",
  dpmpp_2m: "dpmpp_2m",
  dpmpp_2m_sde: "dpmpp_2m_sde",
};
const COMFY_SCHEDULE_IDS: Record<string, string> = {
  karras: "karras",
  exponential: "exponential",
};

const STOCK_LORA_LOADERS = new Set(["LoraLoader", "LoraLoaderModelOnly"]);
// These LoRAs reach only the transformer; elsewhere Studio's one weight would also set the text encoder.
const TRANSFORMER_LORA_FAMILIES = new Set([
  "flux.2-dev",
  "flux.2-klein",
  "flux.3-klein",
  "flux.3-klein-base",
  "krea-2",
  "qwen-image",
  "qwen-image-2.1",
  "qwen-image-edit",
  "z-image",
]);

export function parseComfyPrompt(text: string, family?: string | null): ImportedRecipe | null {
  let graph: ComfyGraph;
  try {
    const parsed: unknown = JSON.parse(text);
    if (
      typeof parsed !== "object" ||
      parsed === null ||
      Array.isArray(parsed)
    ) {
      return null;
    }
    graph = parsed as ComfyGraph;
  } catch {
    return null;
  }
  const at = (link: unknown) =>
    Array.isArray(link) &&
    (typeof link[0] === "string" || typeof link[0] === "number")
      ? graph[String(link[0])]
      : undefined;
  const source = (link: unknown): unknown => {
    for (let hop = 0; hop < 8; hop++) {
      const n = at(link);
      if (n?.class_type !== "ComfySwitchNode") break;
      const setting = at(n.inputs?.switch);
      const on = setting?.class_type === "PrimitiveBoolean" ? setting.inputs?.value : n.inputs?.switch;
      if (typeof on !== "boolean") break;
      link = n.inputs?.[on ? "on_true" : "on_false"];
    }
    return link;
  };
  const node = (link: unknown) => at(source(link));
  const value = (v: unknown, keys: string[], depth = 0): unknown => {
    const linked = node(v);
    if (!linked) {
      return source(v);
    }
    if (depth > 4) {
      return undefined;
    }
    const given = linked.inputs;
    if (!given || typeof given !== "object") return undefined;
    for (const key of keys) {
      if (key in given) {
        return value(given[key], keys, depth + 1);
      }
    }
    return undefined;
  };
  // Only literal text counts, including StringConcatenate of it; a node that changes or generates text gives nothing.
  const textAt = (v: unknown, depth = 0): string | undefined => {
    const given = source(v);
    if (typeof given === "string") return given;
    const n = node(given);
    if (!n?.inputs || depth > 6) return undefined;
    if (n.class_type === "StringConcatenate") {
      const [first, second, between] = [n.inputs.string_a, n.inputs.string_b, n.inputs.delimiter ?? ""].map(
        (part) => textAt(part, depth + 1),
      );
      return first === undefined || second === undefined || between === undefined
        ? undefined
        : first + between + second;
    }
    // ShowText saves what it last displayed beside the text it passes on.
    const shown = n.class_type === "ShowText|pysssss" ? /^text_\d+$/ : null;
    const carried = Object.entries(n.inputs).filter(([key, item]) => typeof item !== "boolean" && !shown?.test(key));
    return carried.length === 1 && COMFY_TEXT_CARRIERS.has(carried[0][0])
      ? textAt(carried[0][1], depth + 1)
      : undefined;
  };
  let fluxGuidance: unknown;
  let control: unknown;
  const pictures = new Set<string>();
  let hopsLeft = 0;
  // The texts behind a conditioning, in order; undefined when the way to them is not certain.
  const textsOf = (start: unknown, positive: boolean): string[] | undefined => {
    let link = source(start);
    for (;;) {
      const given = node(link)?.inputs;
      if (!given || typeof given !== "object" || !Array.isArray(link) || --hopsLeft < 0) return undefined;
      const kind = node(link)?.class_type;
      if (kind === "ConditioningZeroOut") return [];
      if (positive) {
        if (kind === "FluxGuidance" || kind === "CLIPTextEncodeFlux")
          fluxGuidance ??= value(given.guidance, ["guidance", "value"]);
        if (given.control_net) control ??= value(given.control_net, ["control_net_name", "control_net"]);
        else
          for (const [key, item] of Object.entries(given))
            if ((kind === "ReferenceLatent" ? key === "latent" : key.startsWith("image")) && node(item))
              pictures.add(`${String(link[0])} ${key}`);
      }
      const pair = [
        [given.conditioning_1, given.conditioning_2],
        [given.conditioning_to, given.conditioning_from],
      ].find((two) => two.every(node));
      if (pair) {
        const [first, second] = pair.map((side) => textsOf(side, positive));
        return first && second && [...new Set([...first, ...second])];
      }
      const output = Number(link[1] ?? 0);
      const keys = output === 0 ? COMFY_PROMPT_INPUTS : output === 1 ? ["negative_prompt"] : [];
      const written = keys.filter((key) => key in given);
      const next = given.conditioning ?? [given.positive, given.negative][output];
      if (node(next)) {
        if (written.length > 0) return undefined;
        link = source(next);
        continue;
      }
      const texts = written.map((key) => textAt(given[key]));
      if (texts.length === 0 || texts.includes(undefined)) return undefined;
      return [texts.find((text) => text?.trim()) ?? ""];
    }
  };
  const readTexts = (link: unknown, positive: boolean) => {
    hopsLeft = 200;
    return textsOf(link, positive);
  };
  const samplers = Object.values(graph).filter(
    (n) =>
      typeof n?.class_type === "string" && COMFY_SAMPLERS.has(n.class_type),
  );
  const sampler = samplers[0];
  if (!sampler?.inputs) {
    return null;
  }
  let inputs = sampler.inputs;
  if (sampler.class_type === "SamplerCustomAdvanced") {
    const guider = node(inputs.guider)?.inputs ?? {};
    const sigmas = node(inputs.sigmas)?.inputs ?? {};
    inputs = {
      positive: guider.positive ?? guider.conditioning,
      negative: guider.negative,
      cfg: guider.cfg ?? guider.video_cfg,
      model: guider.model,
      noise_seed: node(inputs.noise)?.inputs?.noise_seed,
      steps: sigmas.steps,
      scheduler: sigmas.scheduler,
      denoise: sigmas.denoise,
      sampler_name: node(inputs.sampler)?.inputs?.sampler_name,
      latent_image: inputs.latent_image,
    };
  }
  const notes: string[] = [];
  const texts = (readTexts(inputs.positive, true) ?? []).filter((text) => text.trim());
  const out: ImportedRecipe = { prompt: texts.join("\n") };
  if (texts.length > 1) notes.push(`prompt (joined from ${texts.length} texts of the workflow)`);
  const negative = readTexts(inputs.negative, false);
  if (negative?.length) out.negative_prompt = negative.filter((text) => text.trim()).join("\n");
  const seed = value(inputs.seed ?? inputs.noise_seed, [
    "seed",
    "noise_seed",
    "value",
  ]);
  if (typeof seed === "number") out.seed = seed;
  const steps = value(inputs.steps, ["steps", "value"]);
  if (typeof steps === "number") out.steps = steps;
  const cfg = value(inputs.cfg, ["cfg", "value"]);
  if (typeof fluxGuidance === "number") out.guidance = fluxGuidance;
  else if (typeof cfg === "number") out.guidance = cfg;
  if (!negative && node(inputs.negative) && cfg !== 1) notes.push("negative prompt (could not be read)");
  const denoise = value(inputs.denoise, ["denoise", "value"]);
  if (typeof denoise === "number" && denoise > 0 && denoise < 1) {
    out.strength = denoise;
    out.workflow = "img2img";
  } else if (pictures.size > 0) out.reference_image_count = pictures.size - 1;
  const samplerName = value(inputs.sampler_name, ["sampler_name", "value"]);
  const scheduler = value(inputs.scheduler, ["scheduler", "value"]);
  // ComfyUI normal / simple have no exact Studio schedule, so stay automatic.
  if (typeof samplerName === "string" && samplerName)
    out.sampler = Object.hasOwn(COMFY_SAMPLER_IDS, samplerName)
      ? COMFY_SAMPLER_IDS[samplerName]
      : samplerName;
  if (
    typeof scheduler === "string" &&
    Object.hasOwn(COMFY_SCHEDULE_IDS, scheduler)
  )
    out.schedule_type = COMFY_SCHEDULE_IDS[scheduler];
  const latent = node(inputs.latent_image)?.inputs;
  const width = value(latent?.width, ["width", "value"]);
  const height = value(latent?.height, ["height", "value"]);
  if (typeof width === "number" && typeof height === "number") {
    out.width = width;
    out.height = height;
  }
  const listed = new Set<unknown>();
  const namedLoras = (v: unknown, key = ""): string[] => {
    if (typeof v === "string")
      return /lora/i.test(key) && LORA_EXTENSIONS.test(v)
        ? [v]
        : extractExtraNetworks(v).loras.map((tag) => tag.name);
    if (!v || typeof v !== "object") return [];
    const linked = node(v);
    if (linked) {
      if (listed.has(linked) || !/lora/i.test(key)) return [];
      listed.add(linked);
      return namedLoras(linked.inputs, key);
    }
    const given = v as Record<string, unknown>;
    if (given.on === false || given.active === false) return [];
    return Object.entries(given).flatMap(([k, item]) => {
      const nr = /_(\d+)$/.exec(k)?.[1];
      const off = nr && (given[`switch_${nr}`] === "Off" || Number(nr) > Number(given.lora_count ?? nr));
      return off ? [] : namedLoras(item, `${key} ${k}`);
    });
  };
  // Walks back from the sampler; unshift puts the tags in the order they were applied.
  const modelPath = (n: ComfyGraph[string] | undefined) => {
    const tags: LoraTag[] = [];
    const missed: string[] = [];
    const seen = new Set<unknown>();
    let model: string | undefined;
    n = node(n?.inputs?.model ?? node(n?.inputs?.guider)?.inputs?.model);
    while (n && !seen.has(n) && model === undefined) {
      seen.add(n);
      const given = n.inputs ?? {};
      if (!STOCK_LORA_LOADERS.has(String(n.class_type))) missed.push(...namedLoras(given));
      else {
        const name = value(given.lora_name, ["value"]);
        const weight = value(given.strength_model, ["value"]);
        if (typeof name === "string" && typeof weight === "number" && weight >= 0) {
          if (weight > 0) tags.unshift({ name, weight });
          else if (!oneWeight && value(given.strength_clip, ["value"])) missed.push(name);
        } else missed.push(typeof name === "string" ? name : "of a loader that could not be read");
      }
      const file = COMFY_MODEL_INPUTS.map((k) => given[k]).find((v) => typeof v === "string");
      if (typeof file === "string") model = file;
      if (n.class_type === "QwenImageDiffsynthControlnet") control ??= value(given.model_patch, ["name"]);
      n = node(given.model);
    }
    return { model, tags, missed };
  };
  const oneWeight = TRANSFORMER_LORA_FAMILIES.has(family ?? "");
  const { model, tags, missed } = modelPath(sampler);
  if (model !== undefined) out.model = model;
  else missed.push(...Object.values(graph).flatMap((n) => namedLoras(n?.inputs)));
  const twice = new Set<string>();
  for (const other of samplers.slice(1).map(modelPath)) {
    missed.push(...other.missed);
    for (const { name, weight } of other.tags) {
      const set = tags.filter((t) => t.name === name);
      if (set.length === 0) missed.push(name);
      else if (!set.some((t) => t.weight === weight))
        twice.add(`LoRA ${name} (strength ${weight} for another sampler left out)`);
    }
  }
  const why = family ? "add it by hand" : "load its model first";
  if (!oneWeight) notes.push(...tags.map((t) => `LoRA ${t.name} (strength ${t.weight}, ${why})`));
  for (const name of new Set(missed))
    if (!tags.some((t) => t.name === name)) notes.push(`LoRA ${name} (${why})`);
  notes.push(...twice);
  if (oneWeight && tags.length > 0) out.lora_tags = tags;
  if (typeof control === "string") out.controlnet = control;
  if (notes.length > 0) out.parameters_not_applied = notes;
  return out;
}
