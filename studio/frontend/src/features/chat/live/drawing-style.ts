// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { removeCode } from "../../../lib/safe-svg.ts";
import { type Rect, runsThrough, shared, startMeasuring, textWidth } from "./drawing-layout.ts";
import { type Drawing, elementsIn, pixels, SVG_NS, viewBoxOf } from "./drawing-svg.ts";

export const COLOR_NAMES = ["ink", "muted", "line", "surface", "accent", "good", "bad", "flow"] as const;
export type LiveColorSet = Record<(typeof COLOR_NAMES)[number], string>;

const STILL_AT = 5;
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
const DARK = 0.1;
const LIGHT = 0.5;
const NO_COLOR_RE =
  /^(?:none|transparent|currentcolor|inherit|initial|unset|revert|revert-layer|context-fill|context-stroke)$/i;
const FLOW_RE = /(?:^|\s)flow(?:\s|$)/;
const CSS_ANIMATION_RE = /(?:^|[\s;{])animation(?:-name)?\s*:(?!\s*none\b)/i;
const COUNTED_RE = /:(?:nth|first|only)-(?:child|of-type)/i;
const SMIL = new Set(["animate", "animateTransform", "animateMotion", "animateColor", "set"]);
const FADES_RE = /^(?:(?:(?:fill|stroke)-)?opacity|visibility|display|fill|stroke|color|stroke-dash(?:offset|array))$/i;
const KEYFRAMES_RE = /@(?:-webkit-)?keyframes\s+["']?([\w-]+)["']?\s*\{((?:[^{}]*\{[^{}]*\})*)/gi;
const DOTTED = new Set(["path", "line", "polyline", "polygon", "rect", "circle", "ellipse", "use"]);

type Rule = { selector: string; style: CSSStyleDeclaration; wrap: (css: string) => string };

function lineage(element: Element): Element[] {
  const all: Element[] = [];
  for (let node = element as Element | null; node?.localName; node = node.parentNode as Element | null) all.push(node);
  return all;
}

const isIn = (element: Element, names: readonly string[]) =>
  lineage(element).some(({ localName }) => names.includes(localName));

function make(svg: Element, name: string, attributes: Record<string, string>): Element {
  const element = (svg.ownerDocument as Document).createElementNS(SVG_NS, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  return element;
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

function addDefaults(svg: Element, rules: readonly Rule[], fontFamily: string): void {
  const around = (element: Element, property: string): boolean => {
    for (let node = element; node !== svg; node = node.parentNode as Element) {
      if (named(node, property, rules) !== null) return true;
    }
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

function inherited(element: Element, property: string, rules: readonly Rule[]): string | null {
  for (const node of lineage(element)) {
    const value = named(node, property, rules);
    if (value) return value;
  }
  return null;
}

function fontSize(element: Element, rules: readonly Rule[]): number {
  const root = (element.ownerDocument as Document).documentElement;
  const around = element === root ? 16 : fontSize(element.parentNode as Element, rules);
  const written = (named(element, "font-size", rules) ?? "").replace(/!\s*important\s*$/i, "");
  const [, amount, unit] = /^\s*\+?(\d+(?:\.\d+)?|\.\d+)(r?em|%)\s*$/i.exec(written) ?? [];
  if (!unit) return pixels(written) ?? around;
  if (unit === "%") return (Number(amount) / 100) * around;
  return Number(amount) * (/^rem$/i.test(unit) && element !== root ? fontSize(root, rules) : around);
}

type Motion = Record<"moving" | "fading", Set<Node | null>>;

// Studio can't know where a moving part is. One that only fades stays in its place.
function motionIn(svg: Element, rules: readonly Rule[]): Motion {
  const motion: Motion = { moving: new Set(), fading: new Set() };
  const fades = new Set<string>();
  for (const [, name, frames] of styleText(svg).matchAll(KEYFRAMES_RE)) {
    if (Array.from(frames.matchAll(/([\w-]+)\s*:/g)).every(([, property]) => FADES_RE.test(property))) fades.add(name);
    else fades.delete(name);
  }
  // The "none" for readers who want less motion would hide what the others see.
  const animating = (property: string) => rules.filter(({ style }) => !/^none\b/.test(style.getPropertyValue(property)));
  const lookups = ["animation", "animation-name"].map((property) => [property, animating(property)] as const);
  const onlyFades = (animation: string) =>
    animation.split(/,(?![^()]*\))/).every((one) => one.trim().split(/\s+/).some((word) => fades.has(word)));
  for (const element of [svg, ...elementsIn(svg)]) {
    if (SMIL.has(element.localName)) {
      motion[FADES_RE.test(element.getAttribute("attributeName") ?? "") ? "fading" : "moving"].add(targetOf(element));
    }
    for (const [property, own] of lookups) {
      const animation = named(element, property, own);
      if (animation && animation !== "none") motion[onlyFades(animation) ? "fading" : "moving"].add(element);
    }
  }
  return motion;
}

function staysPut(element: Element, rules: readonly Rule[], { moving }: Motion): boolean {
  if (lineage(element).some((node) => moving.has(node))) return false;
  return ["transform", "translate", "offset-path"].every((property) => !inherited(element, property, rules));
}

function numberOf(element: Element, name: string): number {
  const text = element.getAttribute(name) ?? "";
  const number = Number.parseFloat(text) || 0;
  if (!text.trimEnd().endsWith("%")) return number;
  const [, , width, height] = viewBoxOf((element.ownerDocument as Document).documentElement);
  return (number / 100) * (/y|height/.test(name) ? height : width);
}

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

function freePlace(room: Rect, others: readonly Rect[], within: Rect): Rect {
  // Rounding leaves places that only touch a hair apart or on each other.
  const covers = (place: Rect) => (other: Rect) => shared(place, other) > 0.01;
  const hit = others.filter(covers(room));
  if (hit.length > 100) return room; // A pile-up, not a row.
  // The words of a row share their top and bottom, so even a long one offers few places.
  const ys = new Set(hit.flatMap(({ y, h }) => [y - room.h, y + h]));
  const xs = new Set(hit.flatMap(({ x, w }) => [x - room.w, x + w]));
  const places = [...Array.from(ys, (y) => ({ ...room, y })), ...Array.from(xs, (x) => ({ ...room, x }))]
    .map((place) => ({ place, far: Math.abs(place.x - room.x) + Math.abs(place.y - room.y) }))
    .filter(({ place, far }) => far < 40 && shared(place, within) > room.w * room.h * 0.99)
    .sort((a, b) => a.far - b.far);
  return places.find(({ place }) => !others.some(covers(place)))?.place ?? room;
}

function samePlace(a: Rect, b: Rect, reach: number): boolean {
  return Math.abs(a.y - b.y) < reach && [0, 0.5, 1].some((part) => Math.abs(a.x + a.w * part - b.x - b.w * part) < reach);
}

function clearWords(svg: Element, [left, top, width, height]: Drawing["viewBox"], rules: readonly Rule[], counted: boolean): void {
  startMeasuring();
  const pictures = elementsIn(svg).filter((element) => element.localName === "svg").flatMap(elementsIn);
  const parts = elementsIn(svg).filter(
    (element) => !isIn(element, ["defs", "mask", "clipPath", "marker", "symbol", "pattern"]) && !pictures.includes(element),
  );
  const motion = motionIn(svg, rules);
  const fadeOf = (element: Element) => lineage(element).find((node) => motion.fading.has(node));
  const seenWith = (fade: Element | undefined, element: Element) => !fade || lineage(element).includes(fade);
  const boxes = parts
    .filter((element) => element.localName === "rect" && staysPut(element, rules, motion))
    .map((element) => ({
      x: numberOf(element, "x"),
      y: numberOf(element, "y"),
      w: numberOf(element, "width"),
      h: numberOf(element, "height"),
      // A box that fades by itself is mostly followed by its words, which do the same.
      fade: fadeOf(element.parentNode as Element),
    }));
  const rooms: (Rect & { text: Element; fade: Element | undefined; words: string; from: Rect; bare: Rect })[] = [];
  for (const text of parts) {
    if (text.localName !== "text" || !staysPut(text, rules, motion)) continue;
    const size = fontSize(text, rules);
    let room = roomOf(text, size, rules);
    if (!Number.isFinite(room.w)) continue;
    const [x, y] = [room.x + room.w / 2, room.y + room.h / 2];
    const around = boxes
      .filter((box) => x > box.x && x < box.x + box.w && y > box.y && y < box.y + box.h && box.w < width * 0.95 && seenWith(box.fade, text))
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
    const from = room;
    const fade = fadeOf(text);
    const words = (text.textContent ?? "").replace(/\s+/g, " ").trim();
    const others = rooms.filter((other) => {
      const same = words === other.words;
      // The same words twice in one place are an outline or a shadow. Others there take turns if one fades.
      if ((same || fade !== other.fade) && samePlace(from, other.from, size / 4)) return false;
      // Equal signs in a row, like plus signs or stars, are a pattern. Equal words may stand close.
      if (same && (/^.$/u.test(words) || shared(inside, other.bare) === 0)) return false;
      return seenWith(fade, other.text) || seenWith(other.fade, text);
    });
    const place = freePlace(inside, others, around ?? { x: left, y: top, w: width, h: height });
    if (place.x !== room.x || place.y !== room.y) {
      text.setAttribute("transform", `translate(${(place.x - room.x).toFixed(1)} ${(place.y - room.y).toFixed(1)})`);
      room = place;
    }
    rooms.push({ x: room.x - 4, y: room.y - 2, w: room.w + 8, h: room.h + 4, text, fade, words, from, bare: room });
  }
  const lines = parts.filter(({ localName }) => /^(?:path|line|polyline)$/.test(localName));
  if (rooms.length === 0 || counted || rooms.length * lines.length > 20_000) return;
  const struck = lines.filter((element) => {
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
    return thick < 10 && staysPut(element, rules, motion) && rooms.some((room) => seenWith(room.fade, element) && runsThrough(d, thick, room));
  });
  // A line keeps its gap for as long as it is seen, so only for words that are seen with it.
  for (const [at, fade] of Array.from(new Set(struck.map(fadeOf))).entries()) {
    const lined = struck.filter((element) => fadeOf(element) === fade);
    const id = `live-words${at || ""}`;
    const mask = make(svg, "mask", {
      id,
      maskUnits: "userSpaceOnUse",
      x: String(left - 50),
      y: String(top - 50),
      width: String(width + 100),
      height: String(height + 100),
    });
    const rect = ({ x, y, w, h }: Rect, fill: string) => {
      const [atX, atY, wide, high] = [x, y, w, h].map((value) => value.toFixed(1));
      mask.appendChild(make(svg, "rect", { x: atX, y: atY, width: wide, height: high, fill }));
    };
    rect({ x: left - 50, y: top - 50, w: width + 100, h: height + 100 }, "#fff");
    for (const room of rooms) if (seenWith(room.fade, lined[0])) rect(room, "#000");
    svg.appendChild(mask);
    for (const element of lined) element.setAttribute("mask", `url(#${id})`);
  }
}

function animatesFlow(css: string): boolean {
  return css.split("}").some((part) => {
    const at = part.search(/\.flow(?![\w-])/);
    const body = at === -1 ? -1 : part.indexOf("{", at);
    return body !== -1 && part.includes("animation", body);
  });
}

function addDots(svg: Element, scale: number): boolean {
  if (animatesFlow(styleText(svg))) return false;
  const lines = elementsIn(svg).filter(
    (element) =>
      DOTTED.has(element.localName) &&
      !isIn(element, ["mask", "clipPath", "marker"]) &&
      lineage(element).some((node) => FLOW_RE.test(node.getAttribute("class") ?? "")),
  );
  for (const line of lines) {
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
    else luminance = number(0, kind?.startsWith("ok") ? 1 : 100) ** 3;
    if (parts.length > 3) alpha = number(3, 1);
  }
  if (alpha < 0.5) return "mid";
  return luminance < DARK ? "dark" : luminance > LIGHT ? "light" : "mid";
}

function tonesIn(value: string): Tone[] {
  const plain = value.replace(/url\([^)]*(?:\)|$)/gi, " ").replace(OUR_COLOR_RE, " ");
  const tones = Array.from(plain.matchAll(COLOR_VALUE_RE), ([, hex, kind, list]) => toneOf(hex, kind?.toLowerCase(), list));
  for (const word of plain.replace(COLOR_VALUE_RE, " ").match(/[a-z][a-z-]*/gi) ?? []) {
    if (isColor(word)) tones.push(DARK_NAME_RE.test(word) ? "dark" : LIGHT_NAME_RE.test(word) ? "light" : "mid");
  }
  return tones;
}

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
      else if (property.startsWith("--") && tonesIn(value).some((tone) => tone !== "mid")) return true;
    }
    return ground.length === 0 ? text.includes("dark") : text.length === 0 && ground.includes("light");
  });
}

function isUnder(shape: Element, text: Element): boolean {
  const [x, y] = [numberOf(text, "x"), numberOf(text, "y")];
  if (shape.localName === "rect") {
    const [left, top] = [x - numberOf(shape, "x"), y - numberOf(shape, "y")];
    return left >= 0 && top >= 0 && left <= numberOf(shape, "width") && top <= numberOf(shape, "height");
  }
  const [rx, ry] = ["rx", "ry"].map((name) => numberOf(shape, name) || numberOf(shape, "r"));
  return rx > 0 && ry > 0 && ((x - numberOf(shape, "cx")) / rx) ** 2 + ((y - numberOf(shape, "cy")) / ry) ** 2 <= 1;
}

export function needsWhite({ svg }: Drawing): boolean {
  const rules = styleRules(styleText(svg));
  const tonesOf = (element: Element, property: string): Tone[] => {
    const value = inherited(element, property, rules) ?? "";
    return /url\(/i.test(value) ? ["mid"] : tonesIn(value);
  };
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

function earlier(style: CSSStyleDeclaration): string | null {
  const delay = style.getPropertyValue("animation-delay");
  const short = style.getPropertyValue("animation");
  if (!delay && !short) return null;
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
  from: number | null;
  to: number;
  run: number;
};

const CLOCK_RE = /^(?:(?:(\d+):)?(\d{1,2}):)?(\d+(?:\.\d+)?|\.\d+)(h|min|s|ms)?$/;
const CLOCK_UNIT: Record<string, number> = { h: 3600, min: 60, s: 1, ms: 0.001 };

function clock(text: string | null | undefined): number | null {
  const [, hours = 0, minutes = 0, amount, unit = "s"] = CLOCK_RE.exec(text?.trim() ?? "") ?? [];
  return amount === undefined
    ? null
    : Number(hours) * 3600 + Number(minutes) * 60 + Number(amount) * CLOCK_UNIT[unit];
}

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
    svg.setAttribute("style", `background:${color};${svg.getAttribute("style") ?? ""}`);
    return;
  }
  const [right, bottom] = [x + width, y + height];
  const page = make(svg, "polygon", {
    points: `${x},${y} ${right},${y} ${right},${bottom} ${x},${bottom}`,
    style: `all:initial!important;fill:${color}!important;stroke:none!important`,
  });
  svg.insertBefore(page, svg.firstChild);
}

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
  const own = counted && styleSheets(svg).find((element) => !element.hasAttribute("media") && !element.hasAttribute("type"));
  if (own) own.textContent = defaults + own.textContent;
  else svg.insertBefore(sheet(defaults), svg.firstChild);
  if (as?.file) {
    const plain = (css: string) =>
      css.replace(OUR_COLOR_RE, (use, name: keyof LiveColorSet) =>
        new RegExp(`--${name}\\s*:`).test(written) ? use : colors[name],
      );
    for (const { attributes } of [svg, ...elementsIn(svg)]) {
      for (const attribute of Array.from(attributes)) attribute.value = plain(attribute.value);
    }
    for (const sheet of styleSheets(svg)) sheet.textContent = plain(sheet.textContent ?? "");
    // Last: a change after this could bring code back.
    removeCode(svg);
  }
  return new XMLSerializer().serializeToString(svg);
}

export function drawingAddress(svg: string): string {
  return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
}
