// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// What Studio writes into a repaired drawing. An image can't see the app's styles.

import { type Rect, runsThrough, shared, startMeasuring, textWidth } from "./drawing-layout.ts";
import { type Drawing, elementsIn, SVG_NS } from "./drawing-svg.ts";

export const COLOR_NAMES = ["ink", "muted", "line", "surface", "accent", "good", "bad", "flow"] as const;
export type LiveColorSet = Record<(typeof COLOR_NAMES)[number], string>;

/** The still picture shows a drawing as it looks after this many seconds. */
const STILL_AT = 5;
/** Dots for class="flow", in a drawing 640 wide. */
const DOT = 7;
const DOT_GAP = 28;

const OUR_COLOR_RE = new RegExp(
  `var\\(\\s*--(${COLOR_NAMES.join("|")})\\s*(?:,(?:[^()]|\\([^()]*\\))*)?\\)`,
  "g",
);
const COLOR_VALUE_RE = /#([0-9a-f]{3,8})\b|\b(rgb|hsl|(?:ok)?l(?:ab|ch))a?\(([^()]*)\)/gi;
const DARK_NAME_RE = /^(?:black|navy|indigo|maroon|midnightblue|dark(?:blue|green|red|slate.+|olivegreen))$/i;
const LIGHT_NAME_RE =
  /^(?:light.+|.*white|snow|ivory|azure|beige|linen|seashell|honeydew|mintcream|cornsilk|gainsboro|aliceblue|lavender.*|mistyrose|oldlace|papayawhip|blanchedalmond|bisque)$/i;
/** Luminance: darker can't be read on a dark page, and on lighter a dark page's text can't. */
const DARK = 0.1;
const LIGHT = 0.5;
const NO_COLOR_RE =
  /^(?:none|transparent|currentcolor|inherit|initial|unset|revert|revert-layer|context-fill|context-stroke)$/i;
const FLOW_RE = /(?:^|\s)flow(?:\s|$)/;
const CSS_ANIMATION_RE = /(?:^|[\s;{])animation(?:-name)?\s*:(?!\s*none\b)/i;
/** What one more element in front would change the meaning of. */
const COUNTED_RE = /:(?:nth|first|only)-(?:child|of-type)/i;
const SMIL = new Set(["animate", "animateTransform", "animateMotion", "animateColor", "set"]);
const DOTTED = new Set(["path", "line", "polyline", "polygon", "rect", "circle", "ellipse", "use"]);

type Rule = { selector: string; style: CSSStyleDeclaration; wrap: (css: string) => string };

function isIn(element: Element, names: readonly string[]): boolean {
  for (let node = element as Element | null; node; node = node.parentNode as Element | null) {
    if (names.includes(node.localName)) return true;
  }
  return false;
}

function styleSheets(svg: Element): Element[] {
  return elementsIn(svg).filter((element) => element.localName === "style");
}

function styleText(svg: Element): string {
  return styleSheets(svg)
    .map((sheet) => sheet.textContent ?? "")
    .join("\n")
    .replace(/\/\*[\s\S]*?(?:\*\/|$)/g, " ");
}

/** The model's own style rules, read by the browser. None where it can't, as in tests. */
function styleRules(css: string): Rule[] {
  const rules: Rule[] = [];
  const visit = (list: CSSRuleList, wrap: Rule["wrap"]): void => {
    for (const rule of Array.from(list) as (CSSStyleRule & { cssRules?: CSSRuleList })[]) {
      if (rule.cssText.startsWith("@") && /^@(?:-webkit-)?keyframes/i.test(rule.cssText)) continue;
      const head = rule.selectorText ?? rule.cssText.slice(0, rule.cssText.indexOf("{"));
      if (rule.selectorText && rule.style) rules.push({ selector: head, style: rule.style, wrap });
      if (rule.cssRules) visit(rule.cssRules, (inner) => wrap(`${head}{${inner}}`));
    }
  };
  try {
    const sheet = new CSSStyleSheet();
    sheet.replaceSync(css);
    visit(sheet.cssRules, (inner) => inner);
  } catch {
    // An old browser, or none at all.
  }
  return rules;
}

/** What an element itself says about a property: in its style, a style sheet or an attribute. */
function named(element: Element, property: string, rules: readonly Rule[]): string | null {
  const inline = new RegExp(`(?:^|;)\\s*${property}\\s*:([^;]+)`, "i").exec(element.getAttribute("style") ?? "");
  if (inline) return inline[1].trim();
  for (const { selector, style } of [...rules].reverse()) {
    const value = style.getPropertyValue(property);
    if (!value) continue;
    try {
      if (element.matches(selector)) return value;
    } catch {
      // Not a selector that can be asked about.
    }
  }
  return element.getAttribute(property);
}

function setDefaults(element: Element, defaults: Record<string, string>): void {
  for (const [name, value] of Object.entries(defaults)) {
    if (!element.hasAttribute(name)) element.setAttribute(name, value);
  }
}

/**
 * As attributes, so whatever the model's own styles say about the same element wins. What a group
 * says would lose to them, so that is asked first.
 */
function addDefaults(svg: Element, rules: readonly Rule[], fontFamily: string): void {
  const around = (element: Element, property: string): boolean => {
    for (let node = element; node !== svg; node = node.parentNode as Element) {
      if (named(node, property, rules) !== null) return true;
    }
    // fill="none" on the whole drawing is meant for its shapes.
    return property === "fill" && !/^(?:none)?$/.test(named(svg, "fill", rules) ?? "");
  };
  const offer = (element: Element, fill: string): void => {
    if (!around(element, "fill")) element.setAttribute("fill", fill);
    if (!around(element, "stroke")) element.setAttribute("stroke", "none");
  };
  for (const element of elementsIn(svg)) {
    if (element.localName === "mask") {
      setDefaults(element, { color: "#000", fill: "#000", stroke: "none", "stroke-width": "1" });
    } else if (isIn(element, ["mask"])) {
      continue;
    } else if (element.localName === "text") {
      offer(element, "var(--ink)");
    } else if (element.localName === "marker") {
      offer(element, "var(--line)");
    }
  }
  setDefaults(svg, {
    color: "var(--ink)",
    fill: "none",
    stroke: "var(--line)",
    "stroke-width": "2.5",
    "font-family": fontFamily,
    "font-size": "16",
    "font-weight": "500",
  });
}

/** What it or a group around it says about a property. */
function inherited(element: Element, property: string, rules: readonly Rule[]): string | null {
  for (let node = element as Element | null; node?.localName; node = node.parentNode as Element | null) {
    const value = named(node, property, rules);
    if (value) return value;
  }
  return null;
}

/** Whether it stands where its own numbers say, now and later. */
function staysPut(element: Element, rules: readonly Rule[]): boolean {
  if (Array.from(element.childNodes).some((node) => SMIL.has((node as Element).localName))) return false;
  return ["transform", "animation", "animation-name", "translate", "offset-path"].every((property) => !inherited(element, property, rules));
}

const numberOf = (element: Element, name: string) => Number.parseFloat(element.getAttribute(name) ?? "") || 0;

/** The room that a text takes up. */
function roomOf(text: Element, size: number, rules: readonly Rule[]): Rect {
  const lines: { x: number; y: number; words: string }[] = [{ x: numberOf(text, "x"), y: numberOf(text, "y"), words: "" }];
  for (const node of Array.from(text.childNodes)) {
    const words = (node.textContent ?? "").replace(/\s+/g, " ");
    const part = node as Element;
    const last = lines[lines.length - 1];
    if (part.localName === "tspan" && ["x", "y", "dy"].some((name) => part.hasAttribute(name))) {
      const down = numberOf(part, "dy") * (/em$/.test(part.getAttribute("dy") ?? "") ? size : 1);
      const x = part.hasAttribute("x") ? numberOf(part, "x") : last.x;
      lines.push({ x, y: part.hasAttribute("y") ? numberOf(part, "y") : last.y + down, words });
    } else last.words += words;
  }
  const anchor = inherited(text, "text-anchor", rules);
  const above = /central|middle/.test(inherited(text, "dominant-baseline", rules) ?? "") ? 0.5 : 0.8;
  const rooms = lines.flatMap(({ x, y, words }) => {
    const w = textWidth(words.trim(), size);
    return w > 0 ? [{ x: x - (anchor === "middle" ? w / 2 : anchor === "end" ? w : 0), y: y - above * size, w, h: size }] : [];
  });
  const [x, y] = [Math.min(...rooms.map((room) => room.x)), Math.min(...rooms.map((room) => room.y))];
  return { x, y, w: Math.max(...rooms.map((room) => room.x + room.w)) - x, h: Math.max(...rooms.map((room) => room.y + room.h)) - y };
}

/** The nearest place, not far away, where it covers none of the others. */
function freePlace(room: Rect, others: readonly Rect[], within: Rect): Rect {
  const covers = (place: Rect) => others.filter((other) => shared(place, other) > 0);
  const hit = covers(room);
  if (hit.length === 0) return room;
  const places = hit
    .flatMap(({ x, y, w, h }) => [
      { ...room, y: y - room.h },
      { ...room, y: y + h },
      { ...room, x: x - room.w },
      { ...room, x: x + w },
    ])
    .map((place) => ({ place, far: Math.abs(place.x - room.x) + Math.abs(place.y - room.y) }))
    .filter(({ place, far }) => far < 40 && covers(place).length === 0 && shared(place, within) > room.w * room.h * 0.99)
    .sort((a, b) => a.far - b.far);
  return places[0]?.place ?? room;
}

/**
 * Helps the words that a model placed itself. Those past the edge or on other words move, those too
 * long for their box get smaller, and a line that runs through words has a gap there.
 */
function clearWords(svg: Element, [left, top, width, height]: Drawing["viewBox"], rules: readonly Rule[], counted: boolean): void {
  startMeasuring();
  // The numbers in a picture inside a box count from the corner of that picture.
  const pictures = elementsIn(svg).filter((element) => element.localName === "svg").flatMap(elementsIn);
  const parts = elementsIn(svg).filter(
    (element) => !isIn(element, ["defs", "mask", "clipPath", "marker", "symbol", "pattern"]) && !pictures.includes(element),
  );
  const boxes = parts
    .filter((element) => element.localName === "rect" && staysPut(element, rules))
    .map((element) => ({ x: numberOf(element, "x"), y: numberOf(element, "y"), w: numberOf(element, "width"), h: numberOf(element, "height") }));
  const rooms: Rect[] = [];
  for (const text of parts) {
    if (text.localName !== "text" || !staysPut(text, rules)) continue;
    const size = Number.parseFloat(inherited(text, "font-size", rules) ?? "") || 16;
    let room = roomOf(text, size, rules);
    if (!Number.isFinite(room.w)) continue;
    const [x, y] = [room.x + room.w / 2, room.y + room.h / 2];
    const around = boxes
      .filter((box) => x > box.x && x < box.x + box.w && y > box.y && y < box.y + box.h && box.w < width * 0.95)
      .sort((a, b) => a.w * a.h - b.w * b.h)[0];
    const space = Math.min(width, around && around.w > room.w / 2 ? around.w - 8 : width);
    if (room.w > space) {
      const fitted = Math.max(8, Math.floor((size * space) / room.w));
      text.setAttribute("style", `${text.getAttribute("style") ?? ""};font-size:${fitted}px`);
      room = roomOf(text, fitted, rules);
    }
    const right = Math.max(0, left - room.x) - Math.max(0, room.x + room.w - left - width);
    const down = Math.max(0, top - room.y) - Math.max(0, room.y + room.h - top - height);
    const inside = { ...room, x: room.x + right, y: room.y + down };
    const place = freePlace(inside, rooms, around ?? { x: left, y: top, w: width, h: height });
    if (place.x !== room.x || place.y !== room.y) {
      text.setAttribute("transform", `translate(${(place.x - room.x).toFixed(1)} ${(place.y - room.y).toFixed(1)})`);
      room = place;
    }
    rooms.push({ x: room.x - 4, y: room.y - 2, w: room.w + 8, h: room.h + 4 });
  }
  // One more element would change what the model's rules count.
  if (rooms.length === 0 || counted) return;
  const struck = parts.filter((element) => {
    const d =
      element.localName === "path"
        ? element.getAttribute("d")
        : element.localName === "line"
          ? `M${numberOf(element, "x1")} ${numberOf(element, "y1")}L${numberOf(element, "x2")} ${numberOf(element, "y2")}`
          : element.localName === "polyline"
            ? `M${element.getAttribute("points") ?? ""}`
            : null;
    if (!d || !/^(?:none)?$/.test(inherited(element, "fill", rules) ?? "") || inherited(element, "mask", rules)) return false;
    const thick = Number.parseFloat(inherited(element, "stroke-width", rules) ?? "") || 2.5;
    // A wide one is a pipe or a road, on which words may stand.
    return thick < 10 && staysPut(element, rules) && rooms.some((room) => runsThrough(d, thick, room));
  });
  if (struck.length === 0) return;
  const mask = (svg.ownerDocument as Document).createElementNS(SVG_NS, "mask");
  const rect = (room: Rect, fill: string) => {
    const element = (svg.ownerDocument as Document).createElementNS(SVG_NS, "rect");
    for (const [name, value] of Object.entries({ x: room.x, y: room.y, width: room.w, height: room.h })) element.setAttribute(name, value.toFixed(1));
    element.setAttribute("fill", fill);
    mask.appendChild(element);
  };
  const whole = { x: left - 50, y: top - 50, w: width + 100, h: height + 100 };
  for (const [name, value] of Object.entries({ id: "live-words", maskUnits: "userSpaceOnUse", x: whole.x, y: whole.y, width: whole.w, height: whole.h })) {
    mask.setAttribute(name, String(value));
  }
  rect(whole, "#fff");
  for (const room of rooms) rect(room, "#000");
  svg.appendChild(mask);
  for (const element of struck) element.setAttribute("mask", "url(#live-words)");
}

/** Whether the model's own style sheet animates class="flow". */
function animatesFlow(css: string): boolean {
  return css.split("}").some((part) => {
    const at = part.search(/\.flow(?![\w-])/);
    const body = at === -1 ? -1 : part.indexOf("{", at);
    return body !== -1 && part.includes("animation", body);
  });
}

/** Lays moving dots over each class="flow" line. Returns whether there are any. */
function addDots(svg: Element, scale: number): boolean {
  if (animatesFlow(styleText(svg))) return false;
  const lines = elementsIn(svg).filter((element) => {
    if (!DOTTED.has(element.localName) || isIn(element, ["mask", "clipPath", "marker"])) return false;
    for (let node = element as Element | null; node; node = node.parentNode as Element | null) {
      if (FLOW_RE.test(node.getAttribute?.("class") ?? "")) return true;
    }
    return false;
  });
  for (const line of lines) {
    // With its id, so that rules by id reach the dots as well. A reference finds the first, the line.
    const dots = line.cloneNode(true) as Element;
    for (const name of ["marker-start", "marker-mid", "marker-end", "pathLength"]) dots.removeAttribute(name);
    const moving =
      `fill:none;stroke:var(--flow);stroke-width:${DOT * scale};stroke-linecap:round;` +
      `stroke-dasharray:0 ${DOT_GAP * scale};stroke-dashoffset:0;marker:none;` +
      "animation:live-flow var(--t,1s) linear infinite";
    dots.setAttribute("style", [dots.getAttribute("style"), moving].filter(Boolean).join(";"));
    line.parentNode?.insertBefore(dots, line.nextSibling);
  }
  return lines.length > 0;
}

/** In --t, a plain number means seconds. */
function withSeconds(css: string): string {
  return css.replace(/(--t\s*:\s*)(\d+(?:\.\d+)?|\.\d+)(?=\s*(?:[;}!]|$))/g, "$1$2s");
}

function isColor(value: string): boolean {
  return !NO_COLOR_RE.test(value) && typeof CSS !== "undefined" && CSS.supports("color", value);
}

type Tone = "dark" | "light" | "mid";

function toneOf(hex: string | undefined, kind: string | undefined, list: string): Tone {
  let luminance: number;
  let alpha = 1;
  const linear = (part: number) => (part <= 0.03928 ? part / 12.92 : ((part + 0.055) / 1.055) ** 2.4);
  const bright = ([red, green, blue]: number[]) => 0.2126 * linear(red) + 0.7152 * linear(green) + 0.0722 * linear(blue);
  if (hex) {
    const long = hex.length < 6 ? hex.replace(/./g, "$&$&") : hex;
    const parts = (long.match(/../g) ?? []).map((part) => Number.parseInt(part, 16) / 255);
    luminance = bright(parts);
    alpha = parts[3] ?? 1;
  } else {
    const parts = list.split(/[\s,/]+/).filter(Boolean);
    const number = (at: number, whole: number) =>
      Number.parseFloat(parts[at] ?? "") / (parts[at]?.endsWith("%") ? 100 : whole);
    if (kind === "rgb") luminance = bright([0, 1, 2].map((at) => number(at, 255)));
    else if (kind === "hsl") luminance = linear(number(2, 100));
    // Their lightness is close to the cube root.
    else luminance = number(0, kind?.startsWith("ok") ? 1 : 100) ** 3;
    if (parts.length > 3) alpha = number(3, 1);
  }
  // Mostly what is behind it.
  if (alpha < 0.5) return "mid";
  return luminance < DARK ? "dark" : luminance > LIGHT ? "light" : "mid";
}

/** How dark or light the colours in a value are. Ours aren't among them. */
function tonesIn(value: string): Tone[] {
  const plain = value.replace(/url\([^)]*(?:\)|$)/gi, " ").replace(OUR_COLOR_RE, " ");
  const tones = Array.from(plain.matchAll(COLOR_VALUE_RE), ([, hex, kind, list]) => toneOf(hex, kind?.toLowerCase(), list));
  for (const word of plain.replace(COLOR_VALUE_RE, " ").match(/[a-z][a-z-]*/gi) ?? []) {
    if (isColor(word)) tones.push(DARK_NAME_RE.test(word) ? "dark" : LIGHT_NAME_RE.test(word) ? "light" : "mid");
  }
  return tones;
}

/**
 * Whether CSS, a style sheet or a style attribute, can only be read on a white page: dark text or
 * shapes, or something light behind text in the page's colour. A rule that sets both is fine anywhere.
 */
export function cssNeedsWhite(css: string): boolean {
  return css.split(/[{}]/).some((block) => {
    const text: Tone[] = [];
    const ground: Tone[] = [];
    // A word without a value matches too, or a very long one would be searched again from each letter.
    for (const [, property, value] of block.matchAll(/([\w-]+)(?:\s*:([^;]+))?/g)) {
      if (value === undefined) continue;
      if (/^color$/i.test(property)) text.push(...tonesIn(value));
      else if (/^background(?:-color|-image)?$/i.test(property)) ground.push(...tonesIn(value));
      else if (/^(?:fill|stroke|stop-color)$/i.test(property) && tonesIn(value).includes("dark")) return true;
      // It can be for either.
      else if (property.startsWith("--") && tonesIn(value).some((tone) => tone !== "mid")) return true;
    }
    return ground.length === 0 ? text.includes("dark") : text.length === 0 && ground.includes("light");
  });
}

/** Whether text that starts there stands on the shape. Only for shapes with plain numbers. */
function isUnder(shape: Element, text: Element): boolean {
  const number = (element: Element, name: string) => Number.parseFloat(element.getAttribute(name) ?? "") || 0;
  const [x, y] = [number(text, "x"), number(text, "y")];
  if (shape.localName === "rect") {
    const [left, top] = [x - number(shape, "x"), y - number(shape, "y")];
    return left >= 0 && top >= 0 && left <= number(shape, "width") && top <= number(shape, "height");
  }
  const [rx, ry] = ["rx", "ry"].map((name) => number(shape, name) || number(shape, "r"));
  return rx > 0 && ry > 0 && ((x - number(shape, "cx")) / rx) ** 2 + ((y - number(shape, "cy")) / ry) ** 2 <= 1;
}

/**
 * Whether a drawing can only be read on a white page. Dark parts of a picture are fine on any page,
 * because they stand on its other colours, and light shapes are too, unless they are behind text in
 * the page's colour.
 */
export function needsWhite({ svg }: Drawing): boolean {
  const rules = styleRules(styleText(svg));
  const tonesOf = (element: Element, property: string): Tone[] => {
    for (let node = element as Element | null; node?.localName; node = node.parentNode as Element | null) {
      const value = named(node, property, rules);
      if (value) return /url\(/i.test(value) ? ["mid"] : tonesIn(value);
      if (node === svg) break;
    }
    return [];
  };
  // In a mask, white and black say what to show.
  const parts = elementsIn(svg).filter((element) => !isIn(element, ["mask", "clipPath", "marker"]));
  const shapes = parts.filter(({ localName }) => DOTTED.has(localName));
  const texts = parts.filter(({ localName }) => localName === "text");
  const fills = shapes.map((shape) => ({ shape, tones: tonesOf(shape, "fill") }));
  if (!fills.some(({ tones }) => tones.length > 0 && !tones.includes("dark"))) {
    const dark = (element: Element) => ["fill", "stroke"].some((name) => tonesOf(element, name).includes("dark"));
    return shapes.some(dark) || texts.some((text) => tonesOf(text, "fill").includes("dark"));
  }
  const light = fills.filter(({ tones }) => tones.includes("light")).map(({ shape }) => shape);
  return texts.some(
    (text) =>
      tonesOf(text, "fill").length === 0 &&
      light.some((shape) => shape.parentNode === text.parentNode && isUnder(shape, text)),
  );
}

/** Whether anything in it moves by itself. */
export function drawingMoves({ svg }: Drawing): boolean {
  return (
    CSS_ANIMATION_RE.test(styleText(svg)) ||
    [svg, ...elementsIn(svg)].some(
      (element) =>
        SMIL.has(element.localName) ||
        FLOW_RE.test(element.getAttribute("class") ?? "") ||
        CSS_ANIMATION_RE.test(element.getAttribute("style") ?? ""),
    )
  );
}

/* ---- The still version: the source is changed to have started five seconds earlier. ---- */

function earlier(style: CSSStyleDeclaration): string | null {
  const delay = style.getPropertyValue("animation-delay");
  const short = style.getPropertyValue("animation");
  if (!delay && !short) return null;
  // The short form with a var() in it can't be read, so its delay counts as zero.
  const shifted = delay
    ? delay.split(/,(?![^()]*\))/).map((value) => `calc(${value} - ${STILL_AT}s)`).join(",")
    : `-${STILL_AT}s`;
  const important = style.getPropertyPriority(delay ? "animation-delay" : "animation") ? "!important" : "";
  return `animation-delay:${shifted}${important}`;
}

function holdCss(svg: Element, rules: readonly Rule[]): string {
  for (const element of elementsIn(svg)) {
    const inline = (element as SVGElement).style;
    const shifted = inline ? earlier(inline) : null;
    if (shifted) element.setAttribute("style", `${element.getAttribute("style")};${shifted}`);
  }
  const own = rules.map(({ selector, style, wrap }) => {
    const shifted = earlier(style);
    return shifted ? wrap(`${selector}{${shifted}}`) : "";
  });
  return `:where(*){animation-delay:-${STILL_AT}s}${own.join("")}`;
}

type Start = { offset: number; of?: string; event?: "begin" | "end" };
type Timed = {
  element: Element;
  starts: Start[];
  length: number;
  limit: number;
  /** The latest run, up to the moment the still picture shows. */
  from: number | null;
  to: number;
  run: number;
};

const CLOCK_RE = /^(?:(?:(\d+):)?(\d{1,2}):)?(\d+(?:\.\d+)?|\.\d+)(h|min|s|ms)?$/;
const CLOCK_UNIT: Record<string, number> = { h: 3600, min: 60, s: 1, ms: 0.001 };

/** Seconds, or null for a word such as "indefinite". */
function clock(text: string | null | undefined): number | null {
  const [, hours = 0, minutes = 0, amount, unit = "s"] = CLOCK_RE.exec(text?.trim() ?? "") ?? [];
  return amount === undefined
    ? null
    : Number(hours) * 3600 + Number(minutes) * 60 + Number(amount) * CLOCK_UNIT[unit];
}

/** When an animation starts. A start by a click is left out, because an image gets none. */
function startsOf(begin: string | null): Start[] {
  return (begin ?? "0s").split(";").flatMap((part): Start[] => {
    const [, of, event, sign, amount] =
      /^\s*(?:((?:[^\s.+\-\\]|\\.)+)\.(begin|end)\s*)?([+-])?\s*(\S*?)\s*$/.exec(part) ?? [];
    const time = amount ? clock(amount) : of ? 0 : null;
    if (time === null) return [];
    const offset = sign === "-" ? -time : time;
    return [of ? { offset, of: of.replace(/\\/g, ""), event: event as Start["event"] } : { offset }];
  });
}

function timedOf(element: Element): Timed {
  const get = (name: string) => element.getAttribute(name);
  const once = clock(get("dur")) ?? Number.POSITIVE_INFINITY;
  const times = get("repeatCount");
  const lengths = [
    times === null ? null : once * (Number(times) || Number.POSITIVE_INFINITY),
    get("repeatDur") === null ? null : (clock(get("repeatDur")) ?? Number.POSITIVE_INFINITY),
  ].filter((length) => length !== null);
  return {
    element,
    starts: startsOf(get("begin")),
    length: lengths.length > 0 ? Math.min(...lengths) : once,
    limit: clock(get("end")) ?? Number.POSITIVE_INFINITY,
    from: null,
    to: 0,
    run: 0,
  };
}

/** Plays the animations' start and end times, because one can wait for another. */
function play(all: readonly Timed[]): void {
  type Moment = { time: number; timed: Timed; run?: number };
  const moments: Moment[] = [];
  const tell = (timed: Timed, event: Start["event"], time: number): void => {
    const id = timed.element.getAttribute("id");
    for (const other of id ? all : []) {
      for (const start of other.starts) {
        if (start.of === id && start.event === event) moments.push({ time: time + start.offset, timed: other });
      }
    }
  };
  for (const timed of all) {
    for (const start of timed.starts) if (!start.of) moments.push({ time: start.offset, timed });
  }
  // The cap is for animations that restart each other without taking any time.
  for (let left = 2000; left > 0 && moments.length > 0; left -= 1) {
    moments.sort((a, b) => a.time - b.time);
    const { time, timed, run } = moments.shift() as Moment;
    if (time > STILL_AT) return;
    if (run !== undefined) {
      if (run === timed.run) tell(timed, "end", time);
      continue;
    }
    const restart = timed.element.getAttribute("restart");
    const running = timed.from !== null && timed.to > time;
    if (time >= timed.limit || (timed.from !== null && restart === "never")) continue;
    if (running && restart === "whenNotActive") continue;
    if (running) tell(timed, "end", time);
    timed.from = time;
    timed.to = Math.min(time + timed.length, timed.limit);
    timed.run += 1;
    tell(timed, "begin", time);
    if (Number.isFinite(timed.to)) moments.push({ time: timed.to, timed, run: timed.run });
  }
}

function targetOf(element: Element): Node | null {
  const id = (element.getAttribute("href") ?? element.getAttribute("xlink:href"))?.trim().slice(1);
  if (!id) return element.parentNode;
  return elementsIn(element.ownerDocument as Document).find((other) => other.getAttribute("id") === id) ?? null;
}

function holdSvg(svg: Element): void {
  const all = elementsIn(svg).filter((element) => SMIL.has(element.localName)).map(timedOf);
  play(all);
  const seconds = (time: number) => `${Number(time.toFixed(4))}s`;
  const settled = new Map<Node | null, Set<string>>();
  // The latest one first: it covers what earlier ones left on the same attribute.
  const latestFirst = all
    .map((timed, index) => ({ timed, index }))
    .sort((a, b) => (b.timed.from ?? 0) - (a.timed.from ?? 0) || b.index - a.index);
  for (const { timed } of latestFirst) {
    const { element, from, to, limit } = timed;
    const target = targetOf(element);
    const attribute = element.getAttribute("attributeName") ?? element.localName;
    const covered = settled.get(target) ?? new Set<string>();
    settled.set(target, covered);
    const ended = to <= STILL_AT;
    const gone = from === null || (ended && element.getAttribute("fill") !== "freeze");
    if (gone || covered.has(attribute)) {
      element.parentNode?.removeChild(element);
      continue;
    }
    const has = (name: string) => element.hasAttribute(name);
    const adds = element.getAttribute("additive") === "sum" || (has("by") && !has("from") && !has("values"));
    const mixes = has("to") && !has("from") && element.localName !== "set" && !ended;
    if (!adds && !mixes) covered.add(attribute);
    // Browsers ignore an animation that ended before the picture began, so this one ends just after.
    const shift = ended ? to - 0.001 : STILL_AT;
    element.setAttribute("begin", seconds(from - shift));
    if (Number.isFinite(limit)) element.setAttribute("end", seconds(limit - shift));
    else element.removeAttribute("end");
  }
}

/** What stands behind a drawing in a file: a white page, unless the drawing has a background of its own. */
function addPage(
  svg: Element,
  [x, y, width, height]: Drawing["viewBox"],
  rules: readonly Rule[],
  counted: boolean,
): void {
  const own = ["background", "background-color"]
    .map((property) => named(svg, property, rules))
    .find((value) => value && !NO_COLOR_RE.test(value));
  const color = own ?? "#fff";
  if (counted || (own && !isColor(own))) {
    // Only browsers show a background, but it can be a gradient and it isn't one more element.
    svg.setAttribute("style", `background:${color};${svg.getAttribute("style") ?? ""}`);
    return;
  }
  const page = (svg.ownerDocument as Document).createElementNS(SVG_NS, "polygon");
  const [right, bottom] = [x + width, y + height];
  page.setAttribute("points", `${x},${y} ${right},${y} ${right},${bottom} ${x},${bottom}`);
  // The model's rules can be for every element.
  page.setAttribute("style", `all:initial!important;fill:${color}!important;stroke:none!important`);
  svg.insertBefore(page, svg.firstChild);
}

/**
 * The finished drawing as text. "still" is the picture five seconds in, and "file" is for use
 * outside Studio: on white, with the colours written out. `font` is the chat's typeface.
 */
export function styledDrawing(
  { svg: source, viewBox }: Drawing,
  colors: LiveColorSet,
  as?: { still?: boolean; file?: boolean; font?: { family: string; face: string } | null },
): string {
  const doc = (source.ownerDocument as Document).cloneNode(true) as Document;
  const svg = doc.documentElement;
  const css = styleText(svg);
  const rules = styleRules(css);
  const counted = COUNTED_RE.test(css);
  const written = as?.file ? new XMLSerializer().serializeToString(svg) : "";
  const scale = viewBox[2] / 640;

  addDefaults(svg, rules, as?.font?.family ?? 'system-ui, -apple-system, "Segoe UI", sans-serif');
  clearWords(svg, viewBox, rules, counted);
  const dots = addDots(svg, scale);
  for (const sheet of styleSheets(svg)) sheet.textContent = withSeconds(sheet.textContent ?? "");
  for (const element of elementsIn(svg)) {
    const style = element.getAttribute("style");
    if (style?.includes("--t")) element.setAttribute("style", withSeconds(style));
  }

  const sheet = (css: string): Element => {
    const element = doc.createElementNS(SVG_NS, "style");
    element.appendChild(doc.createTextNode(css));
    return element;
  };
  if (as?.still) {
    holdSvg(svg);
    svg.appendChild(sheet(holdCss(svg, rules)));
  }
  if (as?.file) addPage(svg, viewBox, rules, counted);
  const names = COLOR_NAMES.map((name) => `--${name}:${colors[name]}`).join(";");
  const defaults =
    `${as?.font?.face ?? ""}:where(:root){${names}}:where(text){font-variant-numeric:tabular-nums}` +
    (dots ? `@keyframes live-flow{to{stroke-dashoffset:-${DOT_GAP * scale}}}` : "");
  // Rules that count elements stand in a sheet of the model's, which then takes ours as well.
  const own = counted && styleSheets(svg).find((element) => !element.hasAttribute("media") && !element.hasAttribute("type"));
  if (own) own.textContent = defaults + own.textContent;
  else svg.insertBefore(sheet(defaults), svg.firstChild);
  const text = new XMLSerializer().serializeToString(svg);
  // Outside a browser, few programs know var(). A name that the drawing sets itself has another colour.
  return as?.file
    ? text.replace(OUR_COLOR_RE, (use, name: keyof LiveColorSet) =>
        new RegExp(`--${name}\\s*:`).test(written) ? use : colors[name],
      )
    : text;
}

export function drawingAddress(svg: string): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}
