// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Card macros: the ones character cards in the wild rely on, resolved the way other card apps do. */
export interface MacroContext {
  char: string;
  user: string;
  /** What {{original}} stands for inside a card's prompt override. */
  original?: string;
  /** Every character in the chat, for {{group}}. */
  group?: string[];
  now?: Date;
  random?: () => number;
  /** Stops expanding past this many characters, so a macro-heavy card cannot balloon in memory. */
  limit?: number;
}

const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

function pad(value: number): string {
  return String(value).padStart(2, "0");
}

function roll(spec: string, random: () => number): string {
  // Trimmed first: \s* on both sides of a long whitespace run backtracks polynomially.
  const match = /^(\d*)d(\d+)\s*([+-]\s*\d+)?$/i.exec(spec.trim());
  if (!match) {
    const sides = Number.parseInt(spec, 10);
    return Number.isFinite(sides) && sides > 0 ? String(1 + Math.floor(random() * sides)) : spec;
  }
  const count = Math.min(100, Math.max(1, Number.parseInt(match[1] || "1", 10)));
  const sides = Math.max(1, Number.parseInt(match[2], 10));
  let total = match[3] ? Number.parseInt(match[3].replace(/\s+/g, ""), 10) : 0;
  for (let i = 0; i < count; i += 1) total += 1 + Math.floor(random() * sides);
  return String(total);
}

function choices(body: string): string[] {
  // {{random::a::b}} allows commas inside options; {{random:a,b}} is the short form.
  if (body.startsWith(":")) return body.slice(1).split("::");
  return body.split(/(?<!\\),/).map((part) => part.replace(/\\,/g, ","));
}

/** Removes {{// comments}}; indexOf rather than a lazy regex, which rescans to the end for each unclosed one. */
function stripComments(text: string): string {
  let out = "";
  let from = 0;
  for (;;) {
    const open = text.indexOf("{{//", from);
    const close = open < 0 ? -1 : text.indexOf("}}", open + 4);
    if (close < 0) return out + text.slice(from);
    out += text.slice(from, open);
    from = close + 2;
  }
}

// Stands for {{trim}} until the end; stripped from inserted names so a name cannot fake one.
const TRIM = "\u0000";
const LEGACY_OR_BRACED = /<(?:BOT|CHAR|USER|GROUP|CHARIFNOTGROUP)>|\{\{([^{}]*)\}\}/gi;

export function applyMacros(text: string, context: MacroContext): string {
  if (!text) return "";
  const now = context.now ?? new Date();
  const random = context.random ?? Math.random;
  const group = context.group ?? [context.char];
  // One pass, so a name that reads like a macro is inserted as written, never expanded.
  const literal = (value: string) => value.replaceAll(TRIM, "");
  const limit = context.limit ?? Infinity;
  // Output length so far is the match offset plus what earlier replacements added.
  let grown = 0;
  const out = stripComments(literal(text)).replace(LEGACY_OR_BRACED, (whole, inner: string | undefined, offset: number) => {
    const room = limit - (offset + grown);
    const value = room > 0 ? expand(whole, inner).slice(0, room) : "";
    grown += value.length - whole.length;
    return value;
  });
  function expand(whole: string, inner: string | undefined): string {
    // <BOT> and <CHAR> are {{char}}; <USER>, <GROUP> and <CHARIFNOTGROUP> are their braced names.
    const raw = inner === undefined ? whole.slice(1, -1).replace(/^bot$/i, "char") : inner.trim();
    const lower = raw.toLowerCase();
    switch (lower) {
      case "char":
        return literal(context.char);
      case "user":
        return literal(context.user);
      case "original":
        return literal(context.original ?? "");
      case "group":
      case "charifnotgroup":
        return literal(lower === "charifnotgroup" && group.length <= 1 ? context.char : group.join(", "));
      case "time":
        return now.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
      case "date":
        return now.toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" });
      case "weekday":
        return WEEKDAYS[now.getDay()];
      case "isotime":
        return `${pad(now.getHours())}:${pad(now.getMinutes())}`;
      case "isodate":
        return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}`;
      case "newline":
        return "\n";
      case "noop":
        return "";
      case "trim":
        return TRIM;
      default:
        break;
    }
    const colon = raw.indexOf(":");
    if (colon > 0) {
      const name = raw.slice(0, colon).trim().toLowerCase();
      const rest = raw.slice(colon + 1);
      if (name === "random" || name === "pick") {
        const options = choices(rest).map((option) => literal(option.trim()));
        return options.length ? options[Math.floor(random() * options.length)] : "";
      }
      if (name === "roll") return roll(rest, random);
      // CCv3: comment and hidden_key never reach the prompt.
      if (name === "comment" || name === "hidden_key") return "";
      if (name === "reverse") return literal([...rest.trim()].reverse().join(""));
    }
    return literal(whole);
  }
  // Split rather than /\s*{{trim}}\s*/g, which is quadratic on a long whitespace run.
  const pieces = out.split(TRIM);
  return pieces
    .map((piece, index) => {
      const start = index > 0 ? piece.trimStart() : piece;
      return index < pieces.length - 1 ? start.trimEnd() : start;
    })
    .join("");
}

// Canonical tokens for the macros `applyMacros` expands. Kept beside it so a caller comparing two
// versions of a field (a translation, say) asks the same registry the prompt builder uses.
const RUNTIME_MACRO_NAMES = new Set([
  "char",
  "user",
  "original",
  "group",
  "charifnotgroup",
  "time",
  "date",
  "weekday",
  "isotime",
  "isodate",
  "newline",
  "noop",
  "trim",
]);
const RUNTIME_ARG_MACRO_NAMES = new Set(["random", "pick", "roll", "comment", "hidden_key", "reverse"]);
const MACRO_OR_COMMENT = /<(?:BOT|CHAR|USER|GROUP|CHARIFNOTGROUP|START)>|\{\{([^{}]*)\}\}/gi;

/** The runtime macros in `text`, canonicalised and sorted, so two strings compare equal exactly
 *  when they expand the same macros with the same arguments. `<START>` is included because the
 *  example-dialogue splitter reads it; `{{// …}}` comments are stripped before expansion and are
 *  not counted. */
export function runtimeMacros(text: string): string[] {
  const found: string[] = [];
  const scan = new RegExp(MACRO_OR_COMMENT.source, "gi");
  for (const match of text.matchAll(scan)) {
    const whole = match[0];
    const inner = match[1];
    if (inner === undefined) {
      const name = whole.slice(1, -1).toLowerCase();
      found.push(name === "bot" ? "char" : name);
      continue;
    }
    if (inner.startsWith("//")) continue;
    const raw = inner.trim();
    const lower = raw.toLowerCase();
    if (RUNTIME_MACRO_NAMES.has(lower)) {
      found.push(lower);
      continue;
    }
    const colon = raw.indexOf(":");
    if (colon > 0) {
      const name = raw.slice(0, colon).trim().toLowerCase();
      if (RUNTIME_ARG_MACRO_NAMES.has(name)) found.push(`${name}:${raw.slice(colon + 1).trim()}`);
    }
  }
  return found.sort();
}

/** Only the name macros, for text that must read the same on every send; not <CHAR>, as Vec<char> in a user turn is code. */
export function applyNameMacros(text: string, char: string, user: string): string {
  return text.replace(/\{\{\s*(char|user)\s*\}\}|<(BOT|USER)>/gi, (_whole, braced: string | undefined, angled: string | undefined) =>
    /^(char|bot)$/i.test(braced ?? angled ?? "") ? char : user,
  );
}
