// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type CanvasConsoleEntry, parseCanvasReport } from "../artifacts/canvas-console.ts";
import type { BuiltPage } from "./build-page";

export const PROGRESS_MAX_BYTES = 20_480;
const HEIGHT_MAX = 100_000;
const TEXT_MAX_CHARS = 2048;
const ASK_MAX_CHARS = 2000;

export type PageError = CanvasConsoleEntry & {
  /** The page called prompt(), which doesn't work in a frame. */
  prompt: boolean;
};

/** What a page says, checked and with the line numbers of its own code. */
export type FrameMessage =
  | { event: "loaded" | "alive" }
  | { event: "height"; height: number }
  /** What it paints behind everything, as "#rrggbb". Null if the chat shows through. */
  | { event: "ground"; color: string | null }
  | { event: "storage"; data: Record<string, string> }
  | { event: "ask"; text: string }
  | { event: "error"; error: PageError }
  /** Network access would load it. `site`: another website inside the page, which only works beside the chat. */
  | { event: "blocked"; host: string; site: boolean }
  | { event: "navigated"; address: string };

/** The size the server measures. */
export function progressBytes(data: Record<string, string>): number {
  return new TextEncoder().encode(JSON.stringify(data)).length;
}

// Network access doesn't change the first three, and without its font a page still works.
const NOT_SHOWN = /^(?:form-action|base-uri|object-src|font-src)/;
const FONT_HOST_RE = /(?:^|[.-])fonts?(?:[.-]|$)|(?:^|\.)(?:typekit\.net|fontawesome\.com)$/i;

/** Half a character, as a cut can leave one, can't be sent or saved. */
const whole = (text: string) => text.replace(/\p{Cs}/gu, "\ufffd");

function urlOf(address: string): URL | null {
  try {
    return new URL(address, "https://studio.invalid");
  } catch {
    return null;
  }
}

function readBlocked(blocked: string, directive: string, missing: BuiltPage["missing"]): FrameMessage | null {
  const url = /^\w+:\/\//.test(blocked) ? urlOf(blocked) : null;
  if (!url?.host || NOT_SHOWN.test(directive)) return null;
  if (directive.startsWith("style-src") && FONT_HOST_RE.test(url.hostname)) return null;
  // The library has a line of its own.
  if (missing.some(({ address }) => urlOf(address)?.href === url.href)) return null;
  return { event: "blocked", host: url.host, site: /^(?:frame|child)-src/.test(directive) };
}

/**
 * A page can post anything, so what isn't as agreed is dropped. A line after the model's last one
 * lies in translated code and says nothing.
 */
export function readFrameMessage(
  message: unknown,
  { added, lines, missing }: Pick<BuiltPage, "added" | "lines" | "missing">,
): FrameMessage | null {
  if (typeof message !== "object" || message === null) return null;
  const { type, event, ...fields } = message as Record<string, unknown>;
  if (type !== "unsloth:live-event") return null;
  const text = (value: unknown, max = TEXT_MAX_CHARS) => (typeof value === "string" ? whole(value.slice(0, max)) : "");
  switch (event) {
    case "loaded":
    case "alive":
      return { event };
    case "height": {
      const { height } = fields;
      const fits = typeof height === "number" && Number.isInteger(height) && height >= 0 && height <= HEIGHT_MAX;
      return fits ? { event, height } : null;
    }
    case "ground": {
      const { color } = fields;
      return color === null || (typeof color === "string" && /^#[0-9a-f]{6}$/.test(color)) ? { event, color } : null;
    }
    case "storage": {
      if (typeof fields.data !== "object" || fields.data === null || Array.isArray(fields.data)) return null;
      const entries = Object.entries(fields.data);
      if (!entries.every(([, value]) => typeof value === "string")) return null;
      const data = Object.fromEntries(entries.map(([key, value]) => [whole(key), whole(value)]));
      return progressBytes(data) <= PROGRESS_MAX_BYTES ? { event, data } : null;
    }
    case "ask": {
      const asked = text(fields.text, ASK_MAX_CHARS).trim();
      return asked ? { event, text: asked } : null;
    }
    case "error": {
      const line = Number(fields.line) - added;
      const own = line >= 1 && line <= lines;
      const entry = parseCanvasReport({
        type: "unsloth:artifact-error",
        message: fields.message,
        line: own ? line : 0,
        column: own ? fields.column : 0,
      });
      return entry && { event, error: { ...entry, prompt: fields.kind === "prompt" } };
    }
    case "blocked":
      return readBlocked(text(fields.blockedURI), text(fields.effectiveDirective), missing);
    case "navigated":
      return { event, address: text(fields.address) };
    default:
      return null;
  }
}
