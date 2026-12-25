// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** A computer call in words for its card: the user approves what they can read, not JSON. */

export const COMPUTER_USE_TOOL = "computer";

type Raw = Record<string, unknown>;

const text = (value: unknown): string => (typeof value === "string" ? value : "");
const num = (value: unknown): string =>
  typeof value === "number" || (typeof value === "string" && value.trim() !== "" && !Number.isNaN(Number(value)))
    ? String(Math.round(Number(value)))
    : "?";

const given = (value: unknown) => value !== undefined && value !== null && value !== "";

// x and y first, as the server reads them, so the card names the point that is clicked.
function target(raw: Raw, prefix = ""): string {
  const element = raw[prefix ? "to_element" : "element"];
  if (given(element)) {
    const label = String(element).replace(/^#/, "");
    return /^\d+$/.test(label) ? `control ${label}` : `"${label}"`;
  }
  return point(raw, prefix);
}

function point(raw: Raw, prefix = ""): string {
  const [x, y] = [raw[`${prefix}x`], raw[`${prefix}y`]];
  const pair = raw.coordinate ?? raw.coordinates;
  if (!prefix && !(given(x) && given(y)) && Array.isArray(pair) && pair.length === 2) {
    return `(${num(pair[0])}, ${num(pair[1])})`;
  }
  return `(${num(x)}, ${num(y)})`;
}

// The end may come as a bare coordinate; without a start the server drags from where the pointer is.
function dragSaid(raw: Raw): string {
  const pair = raw.coordinate ?? raw.coordinates;
  if (!given(pair) || given(raw.to_x) || given(raw.to_y)) return `Drag from ${point(raw)} to ${point(raw, "to_")}`;
  let start = "the pointer";
  if (given(raw.x) && given(raw.y)) start = point(raw);
  else if (given(raw.start_coordinate)) start = point({ coordinate: raw.start_coordinate });
  return `Drag from ${start} to ${point({ coordinate: pair })}`;
}

const MODIFIER = /^([lr]?(ctrl|control|shift|alt)|(control|shift|alt|super)_[lr]|ctl|opt|option|cmd|command|super|win|windows|meta|os)$/i;

// Claude names the keys held during a click in `text`; other text there is a label the server ignores.
function holding(raw: Raw): string {
  const held = text(raw.text).trim();
  const holds = given(raw.coordinate) && held !== "" && held.split("+").every((name) => MODIFIER.test(name));
  return holds ? ` holding ${held}` : "";
}

// The server's rule: a list holding any "a+b" is one shortcut per item, else one chord.
function keysText(keys: unknown): string {
  if (Array.isArray(keys)) {
    const names = keys.filter((key) => key !== null && key !== undefined && String(key) !== "").map(String);
    return names.some((name) => name.includes("+") && name !== "+") ? names.join(", then ") : names.join("+");
  }
  const written = text(keys);
  if (written === " ") return "space";
  if (written.trimStart().startsWith("[")) {
    try {
      const listed: unknown = JSON.parse(written);
      if (Array.isArray(listed)) return keysText(listed);
    } catch {
      // Shown as written.
    }
  }
  const words = written.trim().split(/\s+/);
  const isChord =
    !written.includes("+") && words.slice(0, -1).every((word) => MODIFIER.test(word)) && !MODIFIER.test(words[words.length - 1]);
  return words.join(isChord ? "+" : ", then ");
}

const isNumber = (value: unknown) => num(value) !== "?";

// A point the card prints as written; a box or a bad value keeps the call shown as sent.
function pointSaid(raw: Raw): boolean {
  const pair = raw.coordinate ?? raw.coordinates;
  if (pair !== undefined && !(given(raw.x) && given(raw.y) && given(raw.to_x))) {
    return Array.isArray(pair) && pair.length === 2 && pair.every(isNumber);
  }
  if (given(raw.element) || given(raw.to_element)) {
    return [raw.x, raw.y, raw.to_x, raw.to_y].every((value) => value === undefined || isNumber(value));
  }
  return [raw.x, raw.y, raw.to_x, raw.to_y].every((value) => value === undefined || isNumber(value));
}

function one(raw: Raw): string {
  const action = text(raw.action || raw.type).toLowerCase();
  switch (action) {
    case "screenshot":
      return "Look at the screen";
    case "zoom":
      return "Look closer at part of the screen";
    case "click":
      return `Click ${given(raw.element) ? target(raw) : `at ${point(raw)}`}`;
    case "left_click":
      return `Click ${given(raw.element) ? target(raw) : `at ${point(raw)}`}${holding(raw)}`;
    case "double_click":
      return `Double-click ${given(raw.element) ? target(raw) : `at ${point(raw)}`}${holding(raw)}`;
    case "right_click":
      return `Right-click ${given(raw.element) ? target(raw) : `at ${point(raw)}`}${holding(raw)}`;
    case "move":
    case "mouse_move":
      return `Move the pointer to ${target(raw)}`;
    case "drag":
    case "left_click_drag":
      return given(raw.element) || given(raw.to_element)
        ? `Drag from ${target(raw)} to ${target(raw, "to_")}`
        : dragSaid(raw);
    case "scroll": {
      const direction = text(raw.direction || raw.scroll_direction) || "down";
      const aimed = given(raw.element) || "x" in raw || "coordinate" in raw;
      return `Scroll ${direction}${aimed ? ` at ${target(raw)}` : ""}`;
    }
    case "type": {
      // The server's rule: one trailing line end is an Enter, so the card names it.
      let typed = text(raw.text ?? raw.content).replace(/\r\n?/g, "\n");
      let submit = raw.submit === true || raw.press_enter === true;
      if (typed.endsWith("\n") && !typed.slice(0, -1).includes("\n")) {
        typed = typed.slice(0, -1);
        submit = true;
      }
      return `Type "${typed}"${given(raw.element) ? ` into ${target(raw)}` : ""}${submit ? " and press Enter" : ""}`;
    }
    case "key":
    case "keypress":
      return `Press ${keysText(raw.keys ?? raw.key ?? raw.text)}`;
    case "wait":
      return "Wait";
    case "open_app":
      return `Open ${text(raw.name) || "an application"}`;
    default:
      return action ? `Do: ${action}` : "Use the computer";
  }
}

function parseCall(argsText: string | undefined): Raw | null {
  if (!argsText) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(argsText);
  } catch {
    return null;
  }
  return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as Raw) : null;
}

const WHY_CHARS = 80;

/** The model's own claim, so a card waiting on Allow shows the steps instead. */
export function computerCallWhy(argsText: string | undefined): string {
  const why = text(parseCall(argsText)?.why).replace(/\s+/g, " ").trim();
  return why.length > WHY_CHARS ? `${why.slice(0, WHY_CHARS - 1)}…` : why;
}

export function describeComputerCall(argsText: string | undefined): string[] {
  const raw = parseCall(argsText);
  if (!raw) return [];
  const chain = [raw.then, raw.actions, raw.steps].find(Array.isArray) as unknown[] | undefined;
  const first = raw.action || raw.type ? [raw] : [];
  const rest = (chain ?? []).filter((item): item is Raw => !!item && typeof item === "object" && !Array.isArray(item));
  return [...first, ...rest].map(one);
}

// A call carrying any other field is not fully said by its summary.
const SAID = new Set([
  "action", "type", "x", "y", "to_x", "to_y", "element", "to_element", "coordinate", "coordinates", "text", "submit", "keys", "key",
  "direction", "scroll_direction", "name", "why", "then", "actions", "steps", "seconds", "amount", "region",
  "display",
]);

/** When false the card also shows the call as sent: what is approved is never less than what runs. */
export function computerCallFullySaid(argsText: string | undefined): boolean {
  const raw = parseCall(argsText);
  if (!raw) return false;
  const chain = [raw.then, raw.actions, raw.steps].find(Array.isArray) as unknown[] | undefined;
  const isWrapper = (item: Raw) => item === raw && !!chain && !(raw.action || raw.type);
  const items = [raw, ...(chain ?? [])];
  return items.every(
    (item) =>
      !!item &&
      typeof item === "object" &&
      !Array.isArray(item) &&
      Object.keys(item).every((key) => SAID.has(key)) &&
      pointSaid(item as Raw) &&
      !(/_click$/i.test(text((item as Raw).action)) && given((item as Raw).text) && !holding(item as Raw)) &&
      // An action the summary has no words for. A bare wrapper around a chain is not one.
      (isWrapper(item as Raw) || !one(item as Raw).startsWith("Do: ")),
  );
}

const FENCE = /<\/?untrusted_screen_text>/g;

export function plainComputerResult(result: unknown): unknown {
  if (typeof result === "string") return result.replace(FENCE, "");
  if (result && typeof result === "object" && typeof (result as { text?: unknown }).text === "string") {
    return { ...(result as object), text: (result as { text: string }).text.replace(FENCE, "") };
  }
  return result;
}

export type ComputerUseAsk = { risks: string[]; apps: string[] };

const strings = (value: unknown): string[] =>
  Array.isArray(value) ? value.filter((item): item is string => typeof item === "string").slice(0, 8) : [];

export function computerUseAsk(value: unknown): ComputerUseAsk | undefined {
  if (!value || typeof value !== "object") return undefined;
  const { risks, apps } = value as { risks?: unknown; apps?: unknown };
  if (!Array.isArray(risks) && !Array.isArray(apps)) return undefined;
  return { risks: strings(risks), apps: strings(apps) };
}

/** null for a risky call or one opening several apps: those are answered for this time only. */
export function alwaysAllowableApp(ask: ComputerUseAsk | undefined): string | null {
  return ask && ask.risks.length === 0 && ask.apps.length === 1 ? ask.apps[0] : null;
}
