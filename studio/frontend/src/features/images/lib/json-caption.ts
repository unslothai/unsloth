// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// Ideogram 4 was trained only on JSON captions and answers most plain prompts with its own grey
// "Image blocked by safety filter" image (upstream docs/prompting.md). Studio sends the prompt verbatim,
// so the page points the user at the caption format instead of rewriting the prompt.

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

// Placeholders the template inserts. Any "<...>" value counts as unfilled, so an edited placeholder still warns.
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

/**
 * True when the caption still has only a description: a style_description with an empty or placeholder value, or a
 * compositional_deconstruction that is missing, has no background, or has no element with a description. Measured:
 * a caption with only the description gave the safety card on 8 of 8 prompts, as plain text does.
 */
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

/** Which note the prompt box shows: none for other families, an empty prompt or a JSON object. */
export function jsonCaptionNote(family: string | null | undefined, prompt: string): JsonCaptionNote {
  if (!wantsJsonCaption(family)) return null;
  const text = prompt.trim();
  if (!text) return null;
  const caption = parseObject(text);
  if (caption) return captionUnfilled(caption) ? "unfilled" : null;
  return text.startsWith("{") ? "invalid" : "plain";
}

/**
 * The smallest caption the official CaptionVerifier accepts with every section present: the user's text as the
 * high-level description and "<...>" placeholders to replace (the note stays until they are). Key order follows the
 * schema (it is checked), and the output is compact JSON with literal non-ASCII, as the model was trained on.
 */
export function jsonCaptionTemplate(prompt: string): string {
  const p = JSON_CAPTION_PLACEHOLDERS;
  return JSON.stringify({
    high_level_description: prompt.trim(),
    style_description: { aesthetics: p.aesthetics, lighting: p.lighting, medium: p.medium, art_style: p.art_style },
    compositional_deconstruction: { background: p.background, elements: [{ type: "obj", desc: p.desc }] },
  });
}
