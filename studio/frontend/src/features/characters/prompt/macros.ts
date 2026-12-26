// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

export interface MacroContext {
  char: string;
  user: string;
  original?: string;
  group?: string[];
  now?: Date;
  random?: () => number;
  limit?: number;
  model?: string;
}

const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

function pad(value: number): string {
  return String(value).padStart(2, "0");
}

function roll(spec: string, random: () => number): string {
  // Trim first: \s* around long whitespace backtracks polynomially.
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
  if (body.startsWith(":")) return body.slice(1).split("::");
  return body.split(/(?<!\\),/).map((part) => part.replace(/\\,/g, ","));
}

// TRIM and REF are stripped from input so nothing fakes them.
const TRIM = "\u0000";
const REF = "\u0001";
// Deeper braces stay literal, bounding the cost of a hostile card.
const MAX_DEPTH = 16;
const TOKENS = /\{\{(?!\{)|\}\}|<(?:BOT|CHAR|USER|GROUP|CHARIFNOTGROUP)>/gi;

export function applyMacros(text: string, context: MacroContext): string {
  if (!text) return "";
  const now = context.now ?? new Date();
  const random = context.random ?? Math.random;
  const group = context.group ?? [context.char];
  const literal = (value: string) => value.replaceAll(TRIM, "").replaceAll(REF, "");
  const limit = context.limit ?? Infinity;
  const nested: string[] = [];
  let pending = 0;
  const flatten = (value: string, cap = Infinity) => {
    let out = "";
    const stack = [value];
    while (stack.length > 0 && out.length < cap) {
      const pieces = (stack.pop() as string).split(REF);
      for (let i = pieces.length - 1; i > 0; i -= 1) stack.push(i % 2 ? nested[Number(pieces[i])] : pieces[i]);
      out += pieces[0];
    }
    return out.slice(0, cap);
  };
  const source = literal(text);
  const frames = [""];
  let from = 0;
  let literalDepth = 0;
  const close = (value: () => string) => {
    const top = frames.length === 1;
    const room = limit - frames[0].length - (top ? 0 : pending);
    const out = room > 0 ? value() : "";
    if (top) {
      frames[0] += flatten(out, room);
      nested.length = 0;
      pending = 0;
    } else {
      pending += out.length;
      frames[frames.length - 1] += `${REF}${nested.push(out) - 1}${REF}`;
    }
  };
  for (const match of source.matchAll(TOKENS)) {
    frames[frames.length - 1] += source.slice(from, match.index);
    from = match.index + match[0].length;
    if (match[0] === "{{") {
      if (frames.length > MAX_DEPTH) {
        frames[frames.length - 1] += "{{";
        literalDepth += 1;
      } else frames.push("");
    } else if (match[0] !== "}}") {
      close(() => expand(match[0], undefined));
    } else if (literalDepth > 0) {
      frames[frames.length - 1] += "}}";
      literalDepth -= 1;
    } else if (frames.length > 1) {
      const inner = frames.pop() as string;
      close(() => expand(`{{${inner}}}`, inner));
    } else {
      frames[0] += "}}";
    }
  }
  frames[frames.length - 1] += source.slice(from);
  let unclosed = "";
  while (frames.length > 1) unclosed = `{{${frames.pop()}${unclosed}`;
  const out = frames[0] + flatten(unclosed, Math.max(0, limit - frames[0].length));
  function expand(whole: string, inner: string | undefined): string {
    if (inner?.startsWith("//")) return "";
    const raw = inner === undefined ? whole.slice(1, -1).replace(/^bot$/i, "char") : inner.trim();
    const lower = raw.toLowerCase();
    switch (lower) {
      case "char":
        return literal(context.char);
      case "user":
      case "username":
        return literal(context.user);
      case "model":
      case "model_name":
        return literal(context.model ?? "");
      case "language":
        return typeof navigator === "undefined" ? "" : navigator.language;
      case "original":
        return literal(context.original ?? "");
      case "group":
      case "charifnotgroup":
        return literal(lower === "charifnotgroup" && group.length <= 1 ? context.char : group.join(", "));
      case "time":
        return now.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" });
      case "date":
        return now.toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" });
      case "datetime":
        return `${now.toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric" })} ${now.toLocaleTimeString(undefined, { hour: "numeric", minute: "2-digit" })}`;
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
        const options = choices(rest).map((option) => option.trim());
        return options.length ? options[Math.floor(random() * options.length)] : "";
      }
      if (name === "roll") return roll(flatten(rest), random);
      if (name === "comment" || name === "hidden_key") return "";
      if (name === "reverse") return [...flatten(rest).trim()].reverse().join("");
    }
    return whole;
  }
  // /\s*{{trim}}\s*/g would be quadratic on long whitespace.
  const pieces = out.split(TRIM);
  return pieces
    .map((piece, index) => {
      const start = index > 0 ? piece.trimStart() : piece;
      return index < pieces.length - 1 ? start.trimEnd() : start;
    })
    .join("");
}

/** Code like List<User> may appear: no <CHAR>; <BOT>/<USER> only in capitals. */
export function applyNameMacros(text: string, char: string, user: string): string {
  return text.replace(/\{\{\s*(char|user)\s*\}\}|<(BOT|USER)>/gi, (whole, braced: string | undefined, angled: string | undefined) => {
    if (angled !== undefined && angled !== angled.toUpperCase()) {
      return whole;
    }
    return /^(char|bot)$/i.test(braced ?? angled ?? "") ? char : user;
  });
}
