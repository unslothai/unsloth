// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { readWrittenNumber, settledMark, ticksAround } from "../../../lib/written-numbers.ts";
import { pictureSpace } from "./box-picture.ts";

type ViewBox = readonly [x: number, y: number, width: number, height: number];
export type Rect = { x: number; y: number; w: number; h: number };
type Point = readonly [x: number, y: number];
type Lines = { lines: string[]; size: number; w: number; h: number };
type Shape = "box" | "diamond" | "circle" | "cylinder" | "none";
type Box = Rect & {
  element: Element;
  shape: Shape;
  col: number;
  row: number;
  picture: number;
  title: Lines;
  note: Lines;
  inner: Box[];
};
type Arrow = { element: Element; text: string; from: Box; to: Box };

const WIDTH = 676;
const BOX_WIDTHS = [300, 200, 160, 124, 100, 84];
const TEXT = 16;
const SMALL = 13;
const LINE_HEIGHT = 1.3;
const PAD = 14;
const ROW_GAP = 64;
const LANE = 22;
const HEAD = 9;
const LID = 7;
const OUR_FILL_RE = /\b(accent|good|bad|flow)\b/;
const WORD_RE = /[\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]\s*|[^\s\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff\uff00-\uffef]+\s*/g;

const sum = (numbers: number[]) => numbers.reduce((all, one) => all + one, 0);

let pen: CanvasRenderingContext2D | null | undefined;
let family = "";

export function startMeasuring(): void {
  try {
    pen ??= document.createElement("canvas").getContext("2d");
    family = getComputedStyle(document.querySelector(".aui-thread-root") ?? document.body).fontFamily;
  } catch {
    pen = null;
  }
}

export function textWidth(text: string, size: number): number {
  if (!pen) return text.length * size * 0.55;
  pen.font = `500 ${size}px ${family || "sans-serif"}`;
  return pen.measureText(text).width;
}

export function runsThrough(d: string, thick: number, { x, y, w, h }: Rect): boolean {
  if (!pen) return false;
  const path = new Path2D(d);
  const wide = Math.max(4, thick);
  pen.lineCap = pen.lineJoin = "round";
  pen.lineWidth = wide + Math.hypot(w, h);
  const near = pen.isPointInStroke(path, x + w / 2, y + h / 2);
  pen.lineCap = "butt";
  pen.lineJoin = "miter";
  if (!near) return false;
  pen.lineWidth = wide;
  for (let across = 0; across <= w; across += 3) {
    for (const down of [0.25, 0.5, 0.75]) if (pen.isPointInStroke(path, x + across, y + h * down)) return true;
  }
  return false;
}

function wrap(text: string, size: number, width: number): Lines {
  const words = text.trim().match(WORD_RE) ?? [];
  const longest = Math.max(0, ...words.map((word) => textWidth(word.trimEnd(), size)));
  const fitted = longest > width ? Math.max(8, Math.floor((size * width) / longest)) : size;
  const lines: string[] = [];
  for (const word of words) {
    const longer = (lines[lines.length - 1] ?? "") + word;
    if (lines.length > 0 && textWidth(longer.trimEnd(), fitted) <= width) lines[lines.length - 1] = longer;
    else lines.push(word);
  }
  return {
    lines: lines.map((line) => line.trimEnd()),
    size: fitted,
    w: Math.max(0, ...lines.map((line) => textWidth(line.trimEnd(), fitted))),
    h: lines.length * fitted * LINE_HEIGHT,
  };
}

function narrowest(text: string, size: number): number {
  const words = text.match(WORD_RE) ?? [];
  return Math.max(textWidth(text, size) / 2.4, ...words.map((word) => textWidth(word.trimEnd(), size)));
}

export function add(parent: Element, name: string, attributes: Record<string, string | number | null>): Element {
  const element = (parent.ownerDocument as Document).createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) {
    if (value !== null && value !== "") element.setAttribute(key, typeof value === "number" ? String(Math.round(value * 10) / 10) : value);
  }
  return parent.appendChild(element);
}

function group(parent: Element, element: Element): Element {
  const className = (element.getAttribute("class") ?? "").replace(/(^|\s)flow(?=\s|$)/g, " ").trim();
  return add(parent, "g", { id: element.getAttribute("id"), class: className, style: element.getAttribute("style") });
}

const flows = (element: Element) => /(?:^|\s)flow(?:\s|$)/.test(element.getAttribute("class") ?? "");

function write(parent: Element, { lines, size }: Lines, x: number, top: number, anchor: string, fill: string): void {
  lines.forEach((line, i) => {
    const y = top + (i + 0.5) * size * LINE_HEIGHT + size * 0.35;
    const text = add(parent, "text", { x, y, "text-anchor": anchor, "font-size": size, fill, stroke: "none" });
    text.appendChild((parent.ownerDocument as Document).createTextNode(line));
  });
}

function drawArrow(parent: Element, element: Element, points: Point[], flow = flows(element)): void {
  const [tipX, tipY] = points[points.length - 1];
  const [beforeX, beforeY] = points[points.length - 2];
  const [dx, dy] = [Math.sign(tipX - beforeX), Math.sign(tipY - beforeY)];
  const line = [...points.slice(0, -1), [tipX - dx * HEAD, tipY - dy * HEAD] as const];
  let path = `M${line[0].join(" ")}`;
  for (let i = 1; i < line.length; i += 1) {
    const [x, y] = line[i];
    const next = line[i + 1];
    if (!next) {
      path += `L${x} ${y}`;
      continue;
    }
    const near = ([toX, toY]: Point) => {
      const length = Math.hypot(toX - x, toY - y) || 1;
      const part = Math.min(10, length / 2) / length;
      return `${x + (toX - x) * part} ${y + (toY - y) * part}`;
    };
    path += `L${near(line[i - 1])}Q${x} ${y} ${near(next)}`;
  }
  const stroke = element.getAttribute("stroke") ?? "var(--line)";
  add(parent, "path", {
    d: path,
    class: flow ? "flow" : null,
    fill: "none",
    stroke,
    "stroke-dasharray": element.getAttribute("stroke-dasharray"),
  });
  const side = HEAD * 0.6;
  const corners = [
    [tipX, tipY],
    [tipX - dx * HEAD - dy * side, tipY - dy * HEAD - dx * side],
    [tipX - dx * HEAD + dy * side, tipY - dy * HEAD + dx * side],
  ];
  add(parent, "polygon", { points: corners.map((corner) => corner.join(",")).join(" "), fill: stroke, stroke: "none" });
}

const childBoxes = (element: Element) =>
  Array.from(element.childNodes).filter(
    (node) => (node as Element).localName === "box" && (node as Element).namespaceURI === element.namespaceURI,
  ) as Element[];

function wordsOf(element: Element): string {
  const inside = Array.from(element.childNodes).filter((node) => node.nodeType === 3 || (node as Element).localName === "text");
  const text = element.getAttribute("text") || inside.map((node) => node.textContent ?? "").join(" ");
  return text.replace(/\s+/g, " ").trim();
}

function pictureIn(element: Element): Element[] {
  const parts = (Array.from(element.childNodes) as Element[]).filter(
    ({ nodeType, localName }) => nodeType === 1 && !/^(?:box|title|desc)$/.test(localName),
  );
  return parts.some(({ localName }) => !/^(?:text|style)$/.test(localName)) ? parts : [];
}

const contentOf = ({ picture, title, note, inner }: Pick<Box, "picture" | "title" | "note" | "inner">) =>
  (picture > 0 ? picture * 0.6 + 6 : 0) + title.h + note.h + sum(inner.map((box) => box.h + 8));

function measureBox(element: Element, most: number, inside = false): Box {
  const children = childBoxes(element);
  let [shape = "box"] = (inside ? null : /^(?:diamond|circle|cylinder|none)$/.exec(element.getAttribute("shape") ?? "")) ?? [];
  if (children.length > 0 && /diamond|circle/.test(shape)) shape = "box";
  let w = shape === "diamond" ? Math.min(most, 200) : most;
  const room = shape === "diamond" ? w * 0.6 : shape === "circle" ? w * 0.72 : w - PAD * 1.5;
  const picture = pictureIn(element).length > 0 ? Math.min(inside ? 60 : 120, room) : 0;
  const title = wrap(wordsOf(element), inside ? 14 : TEXT, room);
  const note = wrap(element.getAttribute("note") ?? "", inside ? 12 : SMALL, room);
  const inner = children.map((child) => measureBox(child, w - PAD * 1.5, true));
  const [wide, high] = [Math.max(picture, title.w, note.w), contentOf({ picture, title, note, inner })];
  let h = Math.max(high + (inside ? 16 : PAD * 2), inside ? 34 : 52);
  if (shape === "diamond") h = Math.max(64, (high + 8) / (1 - wide / w));
  else if (shape === "cylinder") h += LID * 2;
  else if (shape === "none") [w, h] = [Math.min(w, wide + 16), high + 8];
  else if (shape === "circle") {
    const across = Math.max(64, Math.hypot(wide, high) + 12);
    if (across > w) shape = "box";
    else w = h = across;
  }
  return { element, shape: shape as Shape, col: 0, row: 0, x: 0, y: 0, w, h, picture, title, note, inner };
}

function settle(box: Box, cell: Rect, down = 0.5): void {
  const { w, h } = box.shape === "box" || box.shape === "cylinder" ? cell : box;
  Object.assign(box, { w, h, x: cell.x + (cell.w - w) / 2, y: cell.y + (cell.h - h) * down });
}

function inset({ shape, w, h }: Box, beside: number, upright: boolean): number {
  const [half, deep] = upright ? [w / 2, h / 2] : [h / 2, w / 2];
  const part = Math.min(1, Math.abs(beside) / half);
  return shape === "diamond" ? deep * part : shape === "circle" ? deep * (1 - Math.sqrt(1 - part * part)) : 0;
}

function drawOutline(part: Element, { element, shape, x, y, w, h }: Box, own: string | undefined): void {
  const look = {
    fill: `var(--${own ?? "surface"})`,
    "fill-opacity": own ? 0.16 : null,
    stroke: element.getAttribute("stroke") ?? (own ? `var(--${own})` : "var(--line)"),
    "stroke-dasharray": element.getAttribute("stroke-dasharray"),
  };
  const [right, bottom] = [x + w, y + h];
  if (shape === "box") add(part, "rect", { x, y, width: w, height: h, rx: 12, ...look });
  else if (shape === "circle") add(part, "circle", { cx: x + w / 2, cy: y + h / 2, r: w / 2, ...look });
  else if (shape === "diamond") {
    const corners = [[x + w / 2, y], [right, y + h / 2], [x + w / 2, bottom], [x, y + h / 2]];
    add(part, "polygon", { points: corners.map((corner) => corner.join(",")).join(" "), "stroke-linejoin": "round", ...look });
  } else if (shape === "cylinder") {
    const bow = `A${w / 2} ${LID} 0 0`;
    add(part, "path", { d: `M${x} ${y + LID}${bow} 1 ${right} ${y + LID}V${bottom - LID}${bow} 1 ${x} ${bottom - LID}Z`, ...look });
    add(part, "path", { d: `M${x} ${y + LID}${bow} 0 ${right} ${y + LID}`, fill: "none", stroke: look.stroke });
  }
}

function drawPicture(part: Element, element: Element, x: number, y: number, width: number): void {
  const shapes = pictureIn(element);
  for (const shape of shapes) {
    if (shape.localName === "svg") {
      const [w, h] = ["width", "height"].map((name) => Number.parseFloat(shape.getAttribute(name) ?? "") || 60);
      if (!shape.getAttribute("viewBox")) shape.setAttribute("viewBox", `0 0 ${w} ${h}`);
      for (const [name, value] of [["x", "0"], ["y", "0"], ["width", "100"], ["height", "60"]]) shape.setAttribute(name, value);
    }
  }
  const place = add(part, "svg", { x, y, width, height: width * 0.6, viewBox: pictureSpace(shapes, textWidth) });
  for (const shape of shapes) place.appendChild(shape);
}

function drawBox(parent: Element, box: Box): void {
  const { element, shape, x, y, w, h, picture, title, note, inner } = box;
  const [own] = (shape === "none" ? null : OUR_FILL_RE.exec(element.getAttribute("fill") ?? "")) ?? [];
  const part = group(parent, element);
  drawOutline(part, box, own);
  const lid = shape === "cylinder" ? LID * 2 : 0;
  let top = y + lid + (inner.length > 0 ? PAD - 2 : (h - lid - contentOf(box)) / 2);
  if (picture > 0) {
    drawPicture(part, element, x + (w - picture) / 2, top, picture);
    top += picture * 0.6 + 6;
  }
  write(part, title, x + w / 2, top, "middle", "var(--ink)");
  top += title.h;
  write(part, note, x + w / 2, top, "middle", own ? "var(--ink)" : "var(--muted)");
  top += note.h;
  for (const one of inner) {
    drawBox(part, { ...one, x: x + (w - one.w) / 2, y: top + 8 });
    top += one.h + 8;
  }
}

function toCells(boxes: Box[], columns: number): void {
  const taken = new Set<string>();
  let [col, row] = [0, 1];
  for (const box of boxes) {
    const asked = (name: string, most: number) => {
      const number = Math.round(Number(box.element.getAttribute(name)));
      return number > 0 ? Math.min(number, most) : null;
    };
    const [ownCol, ownRow] = [asked("col", 12), asked("row", 40)];
    if (ownCol !== null || ownRow !== null) [col, row] = [ownCol ?? 1, ownRow ?? row];
    else col += 1;
    while (taken.has(`${col} ${row}`) || (ownCol === null && col > columns)) {
      if (col < columns) col += 1;
      else [col, row] = [1, row + 1];
    }
    taken.add(`${col} ${row}`);
    [box.col, box.row] = [col, row];
  }
}

function readArrows(elements: Element[], boxes: Box[]): Arrow[] {
  type Target = { box: Box; element: Element };
  const ids = new Map<string, Target>();
  const folded = new Map<string, Target>();
  const labels = new Map<string, Target>();
  const name = (box: Box, element: Element) => {
    const target = { box, element };
    const id = element.getAttribute("id");
    if (id) {
      if (!ids.has(id)) ids.set(id, target);
      if (!folded.has(id.toLowerCase())) folded.set(id.toLowerCase(), target);
    }
    const label = wordsOf(element).toLowerCase();
    if (label && !labels.has(label)) labels.set(label, target);
    for (const child of childBoxes(element)) name(box, child);
  };
  for (const box of boxes) name(box, box.element);
  return elements.flatMap((element) => {
    const [from, to] = ["from", "to"].map((end) => {
      const id = (element.getAttribute(end) ?? "").replace(/^#/, "").trim();
      return ids.get(id) ?? folded.get(id.toLowerCase()) ?? labels.get(id.toLowerCase());
    });
    if (!from || !to) return [];
    const text = wordsOf(element);
    const listed = from.box === to.box && (from.element !== from.box.element || to.element !== to.box.element);
    const ends = listed ? [...new Set([from.element, to.element].map(wordsOf))].filter(Boolean).join(" → ") : "";
    return [{ element, text: [ends, text].filter(Boolean).join(": "), from: from.box, to: to.box }];
  });
}

type Spot = readonly [col: number, row: number];
type Way = { arrow: Arrow; spots: Spot[] };
type Part = { way: Way; upright: boolean; along: number; from: number; to: number; lane: number; at: number };

const STEPS: Spot[] = [[1, 0], [0, 1], [-1, 0], [0, -1]];
const loops = ({ from, to }: Arrow) => from === to;
const together = (a: Arrow, b: Arrow) => !loops(a) && !loops(b) && (a.from === b.from || a.to === b.to);

function findWay(arrow: Arrow, boxes: Box[], columns: number, rows: number, ways: Way[]): Spot[] {
  const key = (col: number, row: number) => `${col} ${row}`;
  const full = new Set(boxes.filter((box) => box !== arrow.from && box !== arrow.to).map((box) => key(box.col * 2 - 1, box.row * 2 - 1)));
  const used = new Map<string, number>();
  for (const way of ways) {
    if (together(way.arrow, arrow)) continue;
    way.spots.forEach((spot, i) => {
      const cost = way.arrow.text && (spot[0] + spot[1]) % 2 ? 12 : 0.6;
      used.set(key(...spot), (used.get(key(...spot)) ?? 0) + cost);
      const next = way.spots[i + 1];
      if (next) for (const step of [[spot, next], [next, spot]]) used.set(step.join(" "), 4);
    });
  }
  type Reached = { spot: Spot; step: number; cost: number; before: Reached | null };
  const [endCol, endRow] = [arrow.to.col * 2 - 1, arrow.to.row * 2 - 1];
  const open: Reached[] = [{ spot: [arrow.from.col * 2 - 1, arrow.from.row * 2 - 1], step: -1, cost: 0, before: null }];
  const done = new Set<string>();
  while (open.length > 0) {
    const at = open.reduce((best, one) => (one.cost < best.cost ? one : best));
    open.splice(open.indexOf(at), 1);
    const [col, row] = at.spot;
    if (at.step !== -1 && col === endCol && row === endRow) {
      const spots: Spot[] = [];
      for (let one: Reached | null = at; one; one = one.before) spots.unshift(one.spot);
      return spots;
    }
    if (done.has(`${col} ${row} ${at.step}`)) continue;
    done.add(`${col} ${row} ${at.step}`);
    STEPS.forEach(([right, down], step) => {
      if (at.step !== -1 && step === (at.step + 2) % 4) return;
      const spot: Spot = [col + right, row + down];
      if (spot[0] < 0 || spot[1] < 0 || spot[0] > columns * 2 || spot[1] > rows * 2 || full.has(key(...spot))) return;
      const outside = spot[0] === 0 || spot[1] === 0 || spot[0] === columns * 2 || spot[1] === rows * 2;
      const cost =
        at.cost + 1 + (at.step !== -1 && at.step !== step ? 2.5 : 0) + (outside ? 1.5 : 0) +
        (used.get(key(...spot)) ?? 0) + (used.get(`${key(col, row)} ${key(...spot)}`) ?? 0);
      open.push({ spot, step, cost, before: at });
    });
  }
  return [];
}

function toParts(way: Way): Part[] {
  const parts: Part[] = [];
  way.spots.slice(1).forEach(([col, row], i) => {
    const [colBefore, rowBefore] = way.spots[i];
    const upright = col === colBefore;
    const last = parts[parts.length - 1];
    if (last?.upright === upright) last.to = upright ? row : col;
    else {
      const [along, from, to] = upright ? [col, rowBefore, row] : [row, colBefore, col];
      parts.push({ way, upright, along, from, to, lane: 0, at: 0 });
    }
  });
  return parts;
}

function toLanes(parts: Part[]): void {
  const beside = (a: Part, b: Part) =>
    a !== b && a.upright === b.upright && a.along === b.along && !together(a.way.arrow, b.way.arrow) &&
    Math.min(Math.max(a.from, a.to), Math.max(b.from, b.to)) > Math.max(Math.min(a.from, a.to), Math.min(b.from, b.to));
  parts.forEach((part, i) => {
    const taken = new Set(parts.slice(0, i).filter((other) => beside(part, other)).map(({ lane }) => lane));
    while (taken.has(part.lane)) part.lane += 1;
  });
  for (const part of parts) {
    const most = Math.max(part.lane, ...parts.filter((other) => beside(part, other)).map(({ lane }) => lane));
    part.at = (part.lane - most / 2) * LANE;
  }
}

export const shared = (a: Rect, b: Rect) =>
  Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)) *
  Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));

const stretch = ([x, y]: Point, [toX, toY]: Point): Rect => ({
  x: Math.min(x, toX) - 2,
  y: Math.min(y, toY) - 2,
  w: Math.abs(toX - x) + 4,
  h: Math.abs(toY - y) + 4,
});

function placeWords(text: string, points: Point[], boxes: Rect[], lines: Rect[], others: Rect[], words: Rect[]): { words: Lines; place: Rect } {
  let best: { words: Lines; place: Rect; cost: number } | null = null;
  points.slice(1).forEach((to, i) => {
    const from = points[i];
    const upright = from[0] === to[0];
    const length = Math.hypot(to[0] - from[0], to[1] - from[1]);
    const fit = wrap(text, SMALL, upright ? 140 : Math.max(length - 14, 56));
    const steps = Math.max(1, Math.floor(length / 40));
    for (let step = -steps; step <= steps; step += 1) {
      const along = 0.5 + (step / steps) * 0.38;
      const [x, y] = [from[0] + (to[0] - from[0]) * along, from[1] + (to[1] - from[1]) * along];
      const unclear = others.some((line) => shared(line, { x: x - 1, y: y - 1, w: 2, h: 2 }) > 0) ? 60 : 0;
      for (const side of [0, 1]) {
        const place = upright
          ? { x: side ? x - 9 - fit.w : x + 9, y: y - fit.h / 2, w: fit.w, h: fit.h }
          : { x: x - fit.w / 2, y: side ? y + 5 : y - 5 - fit.h, w: fit.w, h: fit.h };
        const cost =
          unclear +
          sum(boxes.map((box) => shared(place, box) * 4)) +
          sum(words.map((other) => shared(place, other) * 2)) +
          sum(lines.map((line) => (shared(place, line) > 0 ? 200 : 0))) +
          Math.max(0, -place.x, place.x + place.w - WIDTH) * 3 +
          Math.abs(along - 0.5) * 60 + side * 6 + fit.lines.length * 12 + (SMALL - fit.size) * 30 - Math.min(length, 120) / 5;
        if (!best || cost < best.cost) best = { words: fit, place, cost };
      }
    }
  });
  return best ?? { words: wrap(text, SMALL, WIDTH), place: { x: 0, y: 0, w: 0, h: 0 } };
}

function drawGrid(page: Element, elements: Element[], arrowElements: Element[], asked: number, writing: boolean): Rect[] | null {
  const first = elements.map((element) => measureBox(element, 100));
  toCells(first, Math.max(asked, asked ? 0 : 3));
  const columns = Math.max(asked, ...first.map(({ col }) => col));
  const rows = Math.max(...first.map(({ row }) => row));
  const arrows = readArrows(arrowElements, first);
  // Each arrow looks through the whole grid for its way. This much takes about half a second.
  if (arrows.length * ((columns * rows) ** 1.5 + arrows.length * 3) > 90_000) return null;
  const ways: Way[] = [];
  const far = (arrow: Arrow) => (loops(arrow) ? 99 : Math.abs(arrow.from.col - arrow.to.col) + Math.abs(arrow.from.row - arrow.to.row));
  for (const arrow of [...arrows].sort((a, b) => far(a) - far(b))) {
    ways.push({ arrow, spots: findWay(arrow, first, columns, rows, ways) });
  }
  const parts = ways.map(toParts);
  toLanes(parts.flat());

  const needed = parts.map((own) =>
    own.length === 1 && !own[0].upright && Math.abs(own[0].to - own[0].from) === 2 ? narrowest(own[0].way.arrow.text, SMALL) + 18 : 0,
  );
  let boxWidth = BOX_WIDTHS[columns - 1] ?? 84;
  let gap = columns > 1 ? Math.max(34, (WIDTH - columns * boxWidth) / (columns - 1)) : 0;
  const widest = Math.min(Math.max(0, ...needed), 200);
  if (widest > gap) {
    gap = widest;
    boxWidth = Math.max(84, (WIDTH - (columns - 1) * gap) / columns);
  } else if (arrows.length === 0 && !writing && columns > 1) {
    gap = 24;
    boxWidth = (WIDTH - (columns - 1) * gap) / columns;
  }
  const rowGap = arrows.length > 0 || writing ? ROW_GAP : 24;
  const boxes = elements.map((element, i) => ({ ...measureBox(element, boxWidth), col: first[i].col, row: first[i].row }));
  const circles = boxes.filter(({ shape }) => shape === "circle");
  for (const box of circles) box.w = box.h = Math.max(...circles.map(({ w }) => w));
  const heights = Array.from({ length: rows }, (_, i) => Math.max(0, ...boxes.filter(({ row }) => row === i + 1).map(({ h }) => h)));
  const left = columns > 1 ? 0 : (WIDTH - boxWidth) / 2;
  const topOf = (row: number) => sum(heights.slice(0, row - 1)) + (row - 1) * rowGap;
  for (const box of boxes) {
    settle(box, { x: left + (box.col - 1) * (boxWidth + gap), y: topOf(box.row), w: boxWidth, h: heights[box.row - 1] });
  }
  const across = (col: number) =>
    left + (col % 2 ? ((col - 1) / 2) * (boxWidth + gap) + boxWidth / 2 : (col / 2) * (boxWidth + gap) - gap / 2);
  const down = (row: number) =>
    row % 2 ? topOf((row + 1) / 2) + heights[(row - 1) / 2] / 2 : topOf(row / 2 + 1) - rowGap / 2;
  const lineOf = ({ upright, along, at }: Part) => {
    const middle = upright ? across(along) : down(along);
    const beside = parts.flat().filter((part) => part.upright === upright && part.along === along);
    const reach = Math.max(...beside.map((part) => Math.abs(part.at)));
    const half = (upright ? gap : rowGap) / 2;
    const away = upright && beside.every(({ way }) => loops(way.arrow)) ? reach + LANE - half : Math.max(0, reach + LANE - half);
    if (along === 0) return middle + at - away;
    if (along === (upright ? columns : rows) * 2) return middle + at + away;
    const side = (upright ? boxWidth : Math.max(52, heights[(along - 1) / 2])) / 2;
    return middle + at * Math.min(1, (along % 2 ? side - 4 : half - HEAD - 3) / reach);
  };
  const drawn = ways.flatMap(({ arrow }, i) => {
    const own = parts[i];
    if (own.length === 0) return [];
    const middle = own.map(lineOf);
    const end = (box: Box, part: Part, line: number, out: number): Point => {
      const rect = boxes[first.indexOf(box)];
      const cut = inset(rect, line - (part.upright ? rect.x + rect.w / 2 : rect.y + rect.h / 2), part.upright);
      return part.upright
        ? [line, out > 0 ? rect.y + rect.h - cut : rect.y + cut]
        : [out > 0 ? rect.x + rect.w - cut : rect.x + cut, line];
    };
    const last = own.length - 1;
    const points: Point[] = [end(arrow.from, own[0], middle[0], own[0].to - own[0].from)];
    for (let j = 1; j <= last; j += 1) points.push(own[j].upright ? [middle[j], middle[j - 1]] : [middle[j - 1], middle[j]]);
    const [tipX, tipY] = end(arrow.to, own[last], middle[last], own[last].from - own[last].to);
    const back = 3 * Math.sign(own[last].from - own[last].to);
    points.push(own[last].upright ? [tipX, tipY + back] : [tipX + back, tipY]);
    return [{ arrow, points }];
  });
  const lines = drawn.map(({ points }) => points.slice(1).map((to, i) => stretch(points[i], to)));
  const words: Rect[] = [];
  drawn.forEach(({ arrow, points }, i) => {
    const part = group(page, arrow.element);
    drawArrow(part, arrow.element, points);
    if (!arrow.text) return;
    const others = lines.filter((_, j) => j !== i).flat();
    const { words: text, place } = placeWords(arrow.text, points, boxes, lines.flat(), others, words);
    words.push(place);
    write(part, text, place.x + place.w / 2, place.y, "middle", "var(--ink)");
  });
  for (const box of boxes) drawBox(page, box);
  return [...boxes, ...lines.flat(), ...words];
}

function drawSequence(page: Element, elements: Element[], arrowElements: Element[]): Rect[] {
  const columns = elements.length;
  const boxWidth = BOX_WIDTHS[columns - 1] ?? 84;
  const gap = columns > 1 ? Math.max(34, (WIDTH - columns * boxWidth) / (columns - 1)) : 0;
  const boxes = elements.map((element) => measureBox(element, boxWidth));
  const h = Math.max(...boxes.map((box) => box.h));
  boxes.forEach((box, i) => {
    box.col = i;
    settle(box, { x: i * (boxWidth + gap) + (columns > 1 ? 0 : (WIDTH - boxWidth) / 2), y: 0, w: boxWidth, h }, 1);
  });
  const middle = (box: Box) => box.x + box.w / 2;
  const arrows = readArrows(arrowElements, boxes);
  const words: Rect[] = [];
  const upright = add(page, "g", {});
  const steps = arrows.filter(({ element }) => flows(element));
  const seconds = Math.max(3, steps.length * 1.3);
  let y = h + 12;
  for (const arrow of arrows) {
    const { element, from, to, text } = arrow;
    const part = group(page, element);
    const [start, end] = [middle(from), middle(to)];
    let points: Point[];
    if (from === to) {
      const out = from.col === columns - 1 && columns > 1 ? -1 : 1;
      const said = wrap(text, SMALL, Math.max(80, gap));
      const high = Math.max(20, said.h);
      points = [[start, y + 4], [start + out * 26, y + 4], [start + out * 26, y + 4 + high], [start + out * 3, y + 4 + high]];
      const place = { x: out > 0 ? start + 34 : start - 34 - said.w, y: y + 4 + (high - said.h) / 2, w: said.w, h: said.h };
      write(part, said, place.x + place.w / 2, place.y, "middle", "var(--ink)");
      words.push(place);
      y += high + 22;
    } else {
      const said = wrap(text, SMALL, Math.abs(end - start) - 24);
      const place = { x: (start + end - said.w) / 2, y, w: said.w, h: said.h };
      write(part, said, (start + end) / 2, y, "middle", "var(--ink)");
      if (said.lines.length > 0) words.push(place);
      y += said.h + 7;
      points = [[start, y], [end - Math.sign(end - start) * 3, y]];
      y += 16;
    }
    drawArrow(part, element, points, false);
    const turn = steps.indexOf(arrow);
    if (turn === -1) continue;
    const at = points.map((_, i) => ((turn + 0.05 + 0.9 * i / (points.length - 1)) / steps.length).toFixed(4));
    const dot = add(part, "circle", { cx: start, cy: points[0][1], r: 6, fill: "var(--flow)", stroke: "none", opacity: 0 });
    const loop = { dur: `${seconds}s`, repeatCount: "indefinite" };
    const keyTimes = [0, ...at, 1].join(";");
    const move = (axis: 0 | 1) => {
      const stops = points.map((point) => point[axis]);
      const values = [stops[0], ...stops, stops[stops.length - 1]].join(";");
      add(dot, "animate", { attributeName: axis ? "cy" : "cx", values, keyTimes, ...loop });
    };
    move(0);
    if (from === to) move(1);
    add(dot, "animate", { attributeName: "opacity", values: "0;1;0;0", keyTimes: [0, at[0], at[at.length - 1], 1].join(";"), calcMode: "discrete", ...loop });
  }
  for (const box of boxes) {
    const x = middle(box);
    const gaps = words.filter((place) => place.x - 4 < x && place.x + place.w + 4 > x);
    let from = h;
    for (const place of [...gaps, { y: y + 2, h: 0 }]) {
      if (place.y - 2 > from) add(upright, "path", { d: `M${x} ${from}V${place.y - 2}`, "stroke-width": 1.5, "stroke-dasharray": "4 5" });
      from = place.y + place.h + 2;
    }
  }
  for (const box of boxes) drawBox(page, box);
  return [...boxes, ...words, { x: 0, y: 0, w: 1, h: y + 2 }];
}

const ticksFor = (values: number[]) => ticksAround([0, ...values]).map((tick) => Number(tick.toPrecision(12)));

const SERIES = ["var(--accent)", "var(--flow)", "var(--muted)", "var(--ink)"];
const PLOT_HEIGHT = 230;
const TIMES: Record<string, number> = { k: 1e3, K: 1e3, M: 1e6, B: 1e9, T: 1e12 };
const SYMBOLS = new Map([["kelvin", "K"], ["byte", "B"], ["tesla", "T"], ["molar", "M"]]);

function amountsIn(element: Element, multiple = false): string[] {
  const value = element.getAttribute("value")?.trim() ?? "";
  if (!multiple && /\s/.test(value) && readWrittenNumber(value)) return [value];
  return value.split(/,?(?:[ \t\n\r;]+|$)/).filter(Boolean);
}

function readAmounts(texts: string[], unit: string): number[] {
  const symbol = SYMBOLS.get(unit.trim().toLowerCase().replace(/s$/, "")) ?? unit.trim();
  const numbers = texts.map(readWrittenNumber);
  const mark = settledMark([numbers.filter((number) => number !== null)], ".");
  return numbers.map((number, i) => {
    const suffix = number?.unit.replace(/\p{Sc}/gu, "") ?? "";
    const times = suffix !== symbol && Object.hasOwn(TIMES, suffix) ? TIMES[suffix] : 1;
    const value = number ? (number.values[mark] ?? number.values["."] ?? number.values[","]) : Number.parseFloat(texts[i].replace(/,/g, ""));
    const amount = (value ?? Number.NaN) * times;
    return Number.isFinite(amount) ? amount : Number.NaN;
  });
}

function drawChart(page: Element, svg: Element, bars: Element[], levels: Element[]): Rect[] {
  const labels = (svg.getAttribute("names") ?? "").split(",").map((name) => name.trim()).filter(Boolean);
  const written = bars.map((bar) => amountsIn(bar, labels.length > 1).slice(0, SERIES.length));
  const unit = svg.getAttribute("unit")?.trim() ?? "";
  const amounts = readAmounts([...written.flat(), ...levels.map((level) => level.getAttribute("value") ?? "")], unit);
  const ticks = ticksFor(amounts.filter(Number.isFinite));
  const values = written.map((texts) => amounts.splice(0, texts.length));
  const [low, high] = [ticks[0], ticks[ticks.length - 1]];
  const series = Math.max(1, ...values.map(({ length }) => length));
  const names = labels.slice(0, series);
  const asLines = /(?:^|\s)line(?:\s|$)/.test(svg.getAttribute("class") ?? "");
  let top = 10;
  if (names.length > 0) {
    let x = 0;
    let down = 0;
    names.forEach((name, i) => {
      const width = textWidth(name, SMALL);
      if (x > 0 && x + 17 + width > WIDTH) [x, down] = [0, down + 20];
      add(page, "circle", { cx: x + 6, cy: down + 10, r: 5, fill: SERIES[i], stroke: "none" });
      write(page, { lines: [name], size: SMALL, w: 0, h: 0 }, x + 17, down + 1.5, "start", "var(--ink)");
      x += width + 40;
    });
    top += down + 26;
  }
  if (unit) {
    write(page, { lines: [unit], size: SMALL, w: 0, h: 0 }, 0, top - 8, "start", "var(--muted)");
    top += 18;
  }
  const said = levels.map((level) => wrap(wordsOf(level), SMALL, 100));
  const left = Math.max(...ticks.map((tick) => textWidth(String(tick), SMALL))) + 10;
  const right = WIDTH - Math.max(0, ...said.map(({ w }) => w + 8));
  const slot = (right - left) / Math.max(1, bars.length);
  const yOf = (value: number) => top + ((high - value) / (high - low)) * PLOT_HEIGHT;
  for (const tick of ticks) {
    const y = yOf(tick);
    add(page, "path", { d: `M${left} ${y}H${right}`, "stroke-width": 1, opacity: tick === 0 ? 1 : 0.35 });
    write(page, { lines: [String(tick)], size: SMALL, w: 0, h: 0 }, left - 10, y - SMALL * 0.65, "end", "var(--muted)");
  }
  const barWidth = Math.min(56, (slot * 0.72) / series);
  const numbered = !asLines && written.flat().every((text) => textWidth(text, 12) <= Math.max(barWidth, series === 1 ? slot - 2 : 0));
  const widest = Math.max(0, ...bars.flatMap((bar) => wordsOf(bar).split(" ").map((word) => textWidth(word, SMALL))));
  const every = Math.max(1, Math.ceil((widest / 1.25 + 4) / slot));
  const space = Math.min(2, barWidth / 3);
  const drawn: Rect[] = [];
  bars.forEach((bar, i) => {
    const part = group(page, bar);
    const middle = left + (i + 0.5) * slot;
    if (!asLines) {
      const own = series === 1 && OUR_FILL_RE.exec(bar.getAttribute("fill") ?? "")?.[0];
      values[i].forEach((value, one) => {
        const x = middle + (one - values[i].length / 2) * barWidth + space / 2;
        const [y, end] = [yOf(Math.max(0, value || 0)), yOf(Math.min(0, value || 0))];
        if (!Number.isNaN(value)) add(part, "rect", { x, y, width: barWidth - space, height: Math.max(1, end - y), rx: 3, fill: own ? `var(--${own})` : SERIES[one], stroke: "none" });
        const words = { lines: [written[i][one]], size: 12, w: 0, h: 0 };
        if (numbered) write(part, words, x + (barWidth - space) / 2, value < 0 ? end + 2 : y - 18, "middle", "var(--ink)");
      });
    }
    if (i % every !== 0) return;
    const name = wrap(wordsOf(bar), SMALL, slot * every - 4);
    const y = yOf(low) + (numbered && low < 0 ? 22 : 6);
    write(part, name, middle, y, "middle", "var(--ink)");
    drawn.push({ x: middle - name.w / 2, y, w: name.w, h: name.h });
  });
  for (let one = 0; asLines && one < series; one += 1) {
    const points = values.flatMap((row, i) => (Number.isFinite(row[one]) ? [[left + (i + 0.5) * slot, yOf(row[one])]] : []));
    add(page, "polyline", { points: points.map((point) => point.map((at) => at.toFixed(1)).join(",")).join(" "), fill: "none", stroke: SERIES[one], "stroke-linejoin": "round" });
    if (points.length > 24) continue;
    for (const [cx, cy] of points) add(page, "circle", { cx, cy, r: 3.5, fill: SERIES[one], stroke: "none" });
  }
  let free = Number.NEGATIVE_INFINITY;
  levels
    .map((_, i) => ({ words: said[i], y: yOf(amounts[i]) }))
    .filter(({ y }) => Number.isFinite(y))
    .sort((a, b) => a.y - b.y)
    .forEach(({ words, y }) => {
      add(page, "path", { d: `M${left} ${y}H${right}`, stroke: "var(--ink)", "stroke-width": 2, "stroke-dasharray": "6 5" });
      free = Math.max(free, y - words.h / 2);
      write(page, words, right + 8, free, "start", "var(--ink)");
      free += words.h + 2;
    });
  return [...drawn, { x: -4, y: 0, w: WIDTH + 8, h: Math.max(yOf(low), free) }];
}

function drawPie(page: Element, svg: Element, bars: Element[]): ViewBox {
  const radius = 120;
  const unit = svg.getAttribute("unit") ?? "";
  const shares = bars.map((bar) => amountsIn(bar)[0] ?? "");
  const amounts = readAmounts(shares, unit);
  const zeros: string[] = [];
  const parts = bars.flatMap((bar, i) => {
    const [written, value] = [shares[i], amounts[i]];
    const text = `${wordsOf(bar)} ${unit === "%" ? written.replace(/%$/, "") : written}${/^%?$/.test(unit) ? "" : " "}${unit}`;
    if (value === 0) zeros.push(text);
    return value > 0 ? [{ bar, value, text }] : [];
  });
  const whole = sum(parts.map(({ value }) => value));
  let before = 0;
  const names = parts.map(({ bar, value, text }, i) => {
    const [start, end] = [before / whole, (before + value) / whole];
    before += value;
    const at = (turn: number, far: number) =>
      [radius + Math.sin(turn * 2 * Math.PI) * far, radius - Math.cos(turn * 2 * Math.PI) * far].map((one) => one.toFixed(1));
    const middle = (start + end) / 2;
    const gap = Math.min(1 / (radius * 2 * Math.PI), (end - start) / 4);
    const tip = Math.min(radius * 0.8, 1 / Math.sin((end - start) * Math.PI));
    const [x, y] = at(middle, radius * 0.7);
    const [own] = OUR_FILL_RE.exec(bar.getAttribute("fill") ?? "") ?? [];
    const look = { fill: own ? `var(--${own})` : SERIES[i % SERIES.length], "fill-opacity": i < SERIES.length ? null : 0.5, stroke: "none" };
    const part = group(page, bar);
    if (parts.length === 1) add(part, "circle", { cx: radius, cy: radius, r: radius, ...look });
    else {
      const rim = `${radius} ${radius} 0 ${end - start > 0.5 ? 1 : 0} 1 ${at(end - gap, radius).join(" ")}`;
      add(part, "path", { d: `M${at(middle, tip).join(" ")}L${at(start + gap, radius).join(" ")}A${rim}Z`, ...look });
    }
    return add(page, "label", { x, y, text });
  });
  const [left, top, width, height] = drawLabels(page, names, [0, 0, radius * 2, parts.length ? radius * 2 : 0]);
  for (const name of names) page.removeChild(name);
  let bottom = height;
  for (const text of zeros) {
    const lines = wrap(text, 14, width - 12);
    write(page, lines, left + width / 2, top + bottom + 6, "middle", "var(--ink)");
    bottom += lines.h + 8;
  }
  return [left, top, width, bottom || radius * 2];
}

function drawTimeline(page: Element, events: Element[]): Rect[] {
  const dates = events.map((event) => wrap(event.getAttribute("date") ?? "", 14, 130));
  const left = Math.max(...dates.map(({ w }) => w)) + 22;
  const line = add(page, "path", {});
  let y = 0;
  const middles = events.map((event, i) => {
    const part = group(page, event);
    const text = wrap(wordsOf(event), TEXT, WIDTH - left - 24);
    const note = wrap(event.getAttribute("note") ?? "", SMALL, WIDTH - left - 24);
    const h = Math.max(dates[i].h, text.h + note.h);
    const middle = y + (TEXT * LINE_HEIGHT) / 2;
    const [own = "accent"] = OUR_FILL_RE.exec(event.getAttribute("fill") ?? "") ?? [];
    write(part, dates[i], left - 22, middle - (14 * LINE_HEIGHT) / 2, "end", "var(--muted)");
    add(part, "circle", { cx: left, cy: middle, r: 5, fill: `var(--${own})`, stroke: "none" });
    write(part, text, left + 22, y, "start", "var(--ink)");
    write(part, note, left + 22, y + text.h, "start", "var(--muted)");
    y += h + 14;
    return middle;
  });
  line.setAttribute("d", `M${left} ${middles[0]}V${middles[middles.length - 1]}`);
  return [{ x: -4, y: 0, w: WIDTH + 8, h: y - 14 }];
}

function drawLabels(page: Element, elements: Element[], [x, y, width, height]: ViewBox): ViewBox {
  const spots = elements.flatMap((element) => {
    const [spotX, spotY] = ["x", "y"].map((name) => Number.parseFloat(element.getAttribute(name) ?? ""));
    const text = wordsOf(element);
    return text && Number.isFinite(spotX) && Number.isFinite(spotY) ? [{ element, text, spotX, spotY }] : [];
  });
  if (spots.length === 0) return [x, y, width, height];
  spots.sort((a, b) => a.spotX - b.spotX);
  const half = spots.length / 2;
  const onLeft = spots.filter(({ spotX }) => spotX < x + width / 2).length;
  const split = Math.max(Math.ceil(half) - 1, Math.min(Math.floor(half) + 1, onLeft));
  const plain = spots.map(({ text }) => wrap(text, 14, 130));
  const column = Math.max(...plain.map(({ w }) => w)) + 6;
  const scale = Math.max(1, width / Math.max(200, WIDTH - 2 * (column + 26)));
  let [top, bottom] = [y, y + height];
  const place = (side: typeof spots, left: boolean) => {
    side.sort((a, b) => a.spotY - b.spotY);
    const texts = side.map(({ text }) => wrap(text, 14 * scale, 130 * scale));
    const space = 8 * scale;
    const tops: number[] = [];
    texts.forEach(({ h }, i) => {
      const lowest = i === 0 ? y : tops[i - 1] + texts[i - 1].h + space;
      tops.push(Math.max(lowest, side[i].spotY - h / 2));
    });
    for (let i = tops.length - 1, limit = y + height; i >= 0; i -= 1) {
      tops[i] = Math.min(tops[i], limit - texts[i].h);
      limit = tops[i] - space;
    }
    texts.forEach((said, i) => {
      const { element, spotX, spotY } = side[i];
      const edge = left ? x - 26 * scale : x + width + 26 * scale;
      const part = group(page, element);
      const middle = tops[i] + said.h / 2;
      const away = left ? 6 * scale : -6 * scale;
      add(part, "path", { d: `M${edge + away} ${middle}L${spotX} ${spotY}`, fill: "none", stroke: "var(--line)", "stroke-width": 1.5 * scale });
      add(part, "circle", { cx: spotX, cy: spotY, r: 3.5 * scale, fill: "var(--ink)", stroke: "var(--surface)", "stroke-width": 1.5 * scale });
      write(part, said, edge, tops[i], left ? "end" : "start", "var(--ink)");
      top = Math.min(top, tops[i]);
      bottom = Math.max(bottom, tops[i] + said.h);
    });
  };
  place(spots.slice(0, split), true);
  place(spots.slice(split), false);
  const side = (column + 26) * scale;
  return [x - side, top, width + 2 * side, bottom - top];
}

export function layOut(svg: Element, viewBox: ViewBox, writing: boolean): ViewBox | null {
  const named = (name: string) => Array.from(svg.getElementsByTagNameNS(svg.namespaceURI, name));
  const boxes = named("box").filter((box) => {
    const parent = box.parentNode as Element;
    return parent.localName !== "box" || parent.namespaceURI !== svg.namespaceURI;
  });
  const [arrows, labels, bars, levels, events] = ["arrow", "label", "bar", "level", "event"].map(named);
  const [, kind] = /(?:^|\s)(sequence|chart|timeline)(?:\s|$)/.exec(svg.getAttribute("class") ?? "") ?? [];
  const asked = Math.min(12, Math.max(0, Math.round(Number(svg.getAttribute("cols"))) || 0));
  const hasShapes = pictureIn(svg).length > 0 || named("text").length > 0;
  if (boxes.length + labels.length + bars.length + events.length === 0 && (hasShapes || !(writing && (kind || asked)))) return viewBox;
  startMeasuring();
  let size = viewBox;
  const own = labels.length === 0 || boxes.length + bars.length + events.length > 0;
  if (own) for (const name of ["width", "height"]) svg.removeAttribute(name);
  if (bars.length > 0 && /(?:^|\s)pie(?:\s|$)/.test(svg.getAttribute("class") ?? "")) {
    size = drawPie(add(svg, "g", {}), svg, bars);
  } else if (own) {
    const page = add(svg, "g", {});
    const drawn =
      bars.length > 0
        ? drawChart(page, svg, bars, levels)
        : events.length > 0
          ? drawTimeline(page, events)
          : boxes.length === 0
            ? []
            : kind === "sequence"
              ? drawSequence(page, boxes, arrows)
              : drawGrid(page, boxes, arrows, asked, writing);
    if (!drawn) return null;
    const [left, top] = [Math.min(0, ...drawn.map(({ x }) => x)), Math.min(0, ...drawn.map(({ y }) => y))];
    const right = Math.max(WIDTH, ...drawn.map(({ x, w }) => x + w));
    const bottom = Math.max(52, ...drawn.map(({ y, h }) => y + h));
    size = [left - 2, top - 2, right - left + 4, bottom - top + 4];
  } else {
    size = drawLabels(add(svg, "g", {}), labels, viewBox);
  }
  for (const element of [...boxes, ...arrows, ...labels, ...bars, ...levels, ...events]) element.parentNode?.removeChild(element);
  return size;
}
