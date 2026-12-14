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

export type JsonCaptionNote = "plain" | "invalid" | null;

export function wantsJsonCaption(family: string | null | undefined): boolean {
  return family != null && JSON_CAPTION_FAMILIES.has(family);
}

function isJsonObject(text: string): boolean {
  try {
    const value: unknown = JSON.parse(text);
    return typeof value === "object" && value !== null && !Array.isArray(value);
  } catch {
    return false;
  }
}

/** Which note the prompt box shows: none for other families, an empty prompt or a JSON object. */
export function jsonCaptionNote(family: string | null | undefined, prompt: string): JsonCaptionNote {
  if (!wantsJsonCaption(family)) return null;
  const text = prompt.trim();
  if (!text || isJsonObject(text)) return null;
  return text.startsWith("{") ? "invalid" : "plain";
}

/**
 * The smallest caption the official CaptionVerifier accepts with every section present, the user's text as the
 * high-level description and the rest left empty to fill in. Key order follows the schema (it is checked), and
 * the output is compact JSON with literal non-ASCII, as the model was trained on.
 */
export function jsonCaptionTemplate(prompt: string): string {
  return JSON.stringify({
    high_level_description: prompt.trim(),
    style_description: { aesthetics: "", lighting: "", medium: "", art_style: "" },
    compositional_deconstruction: { background: "", elements: [{ type: "obj", desc: "" }] },
  });
}
