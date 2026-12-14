// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Ideogram 4 returns a safety-filter image for most plain prompts, so the page hints at JSON captions and never rewrites the prompt.

export const JSON_CAPTION_FAMILIES: ReadonlySet<string> = new Set(["ideogram-4"]);

export const JSON_CAPTION_GUIDE_URL =
  "https://github.com/ideogram-oss/ideogram4/blob/main/docs/prompting.md";

export const JSON_CAPTION_HINT =
  "Ideogram 4 works best with JSON captions; plain prompts often return a 'blocked by safety filter' image.";

export const JSON_CAPTION_INVALID_HINT =
  "This prompt starts like JSON but does not parse, so Ideogram 4 reads it as plain text.";

export const JSON_CAPTION_UNFILLED_HINT =
  "Fill in style_description and the elements (subject, background, any text to render); a caption with only a " +
  "description still often returns the safety card.";

// Keep placeholders "<...>"-wrapped: blank() treats those as unfilled.
export const JSON_CAPTION_PLACEHOLDERS = {
  aesthetics: "<mood, e.g. warm, playful>",
  lighting: "<lighting, e.g. soft daylight>",
  medium: "<medium, e.g. illustration>",
  art_style: "<art style, e.g. flat vector, bold outlines>",
  background: "<background and setting>",
  desc: "<main subject, with details>",
} as const;

export type JsonCaptionNote = "plain" | "invalid" | "unfilled" | null;

export function wantsJsonCaption(family: string | null | undefined): boolean {
  return family != null && JSON_CAPTION_FAMILIES.has(family);
}

type Obj = Record<string, unknown>;

function asObject(value: unknown): Obj | null {
  return typeof value === "object" && value !== null && !Array.isArray(value) ? (value as Obj) : null;
}

function parseObject(text: string): Obj | null {
  try {
    return asObject(JSON.parse(text));
  } catch {
    return null;
  }
}

function blank(value: unknown): boolean {
  if (typeof value !== "string") return value == null;
  const v = value.trim();
  return v === "" || (v.startsWith("<") && v.endsWith(">"));
}

/** Flags description-only captions, which got the safety card 8 of 8 times: blank style, no background, or no element with desc or text. */
export function captionUnfilled(caption: Obj): boolean {
  const style = caption.style_description;
  if (style !== undefined) {
    const sd = asObject(style);
    if (!sd || Object.keys(sd).length === 0 || Object.values(sd).some((v) => !Array.isArray(v) && blank(v))) return true;
  }
  const cd = asObject(caption.compositional_deconstruction);
  if (!cd || blank(cd.background)) return true;
  const elements = Array.isArray(cd.elements) ? cd.elements : [];
  return !elements.some((e) => {
    const el = asObject(e);
    return el !== null && (!blank(el.desc) || (el.type === "text" && !blank(el.text)));
  });
}

export function jsonCaptionNote(family: string | null | undefined, prompt: string): JsonCaptionNote {
  if (!wantsJsonCaption(family)) return null;
  const text = prompt.trim();
  if (!text) return null;
  const caption = parseObject(text);
  if (caption) return captionUnfilled(caption) ? "unfilled" : null;
  return text.startsWith("{") ? "invalid" : "plain";
}

/** Smallest caption the official CaptionVerifier accepts; its key order is checked, so keep it. */
export function jsonCaptionTemplate(prompt: string): string {
  const p = JSON_CAPTION_PLACEHOLDERS;
  return JSON.stringify({
    high_level_description: prompt.trim(),
    style_description: { aesthetics: p.aesthetics, lighting: p.lighting, medium: p.medium, art_style: p.art_style },
    compositional_deconstruction: { background: p.background, elements: [{ type: "obj", desc: p.desc }] },
  });
}
