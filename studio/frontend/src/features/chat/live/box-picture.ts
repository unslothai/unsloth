// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

type Bounds = readonly [left: number, top: number, right: number, bottom: number];
type Point = readonly [x: number, y: number];
/** Scale and shift, first for x and then for y. */
type Place = readonly [scaleX: number, scaleY: number, x: number, y: number];
type Seen = { bounds: Bounds; moves: boolean };
type TextWidth = (text: string, size: number) => number;

const [WIDE, HIGH] = [100, 60];
const AS_GIVEN = `0 0 ${WIDE} ${HIGH}`;
const [SLACK, MARGIN] = [1, 2];
const NUMBER = "[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?!\\d)(?:e[+-]?\\d+(?!\\d))?";
const NUMBER_RE = new RegExp(NUMBER, "gi");
// The two flags of an arc may stand right before the next number: a9 9 0 11-18 0.
const ARC_RE = new RegExp(`(${NUMBER})#(${NUMBER})#(${NUMBER})#([01])#([01])#(${NUMBER})#(${NUMBER})`.replaceAll("#", "[\\s,]*"), "gi");
const MOVE_RE = /(translate|scale)\s*\(([^)]*)\)/gi;
const COMMAND_RE = /([mlhvcsqtaz])([^mlhvcsqtaz]*)/gi;
const NUMBERS_IN_COMMAND: Record<string, number> = { m: 2, l: 2, h: 1, v: 1, c: 6, s: 4, q: 4, t: 2, a: 7 };
const PLACE_NAME_RE = /^(?:[xy][12]?|c[xy]|d|points)$/;

const numbersIn = (text: string | null) => (text?.match(NUMBER_RE) ?? []).map(Number);
/** An attribute of a shape, or of the groups around it. */
function inherited(shape: Element, name: string): string | null {
  for (let at: Element | null = shape; at && (at === shape || at.localName === "g"); at = at.parentNode as Element | null) {
    const value = at.getAttribute(name);
    if (value) return value;
  }
  return null;
}

const elementsOf = (parent: Element) =>
  (Array.from(parent.childNodes) as Element[]).filter(({ nodeType }) => nodeType === 1);

function boundsOf(points: readonly Point[]): Bounds {
  const [xs, ys] = [points.map(([x]) => x), points.map(([, y]) => y)];
  const least = (all: number[]) => all.reduce((one, other) => Math.min(one, other), Infinity);
  const most = (all: number[]) => all.reduce((one, other) => Math.max(one, other), -Infinity);
  return [least(xs), least(ys), most(xs), most(ys)];
}

/** Where an arc reaches farthest between its two ends. */
function arcPoints([x, y]: Point, [rx, ry, turn, large, sweep, toX, toY]: number[]): Point[] {
  // A flat arc is measured as a circle and pressed flat again.
  const flat = turn % 180 === 0 && rx && ry ? Math.abs(ry / rx) : 1;
  const [halfX, halfY] = [(toX - x) / 2, (toY - y) / 2 / flat];
  const half = Math.hypot(halfX, halfY);
  if (!half) return [];
  const r = Math.max(Math.abs(rx), flat === 1 ? Math.abs(ry) : 0, half);
  const away = (Math.sqrt(r * r - half * half) / half) * (large === sweep ? -1 : 1);
  const [middleX, middleY] = [x + halfX - halfY * away, y / flat + halfY + halfX * away];
  const round = Math.PI * 2;
  const start = Math.atan2(y / flat - middleY, x - middleX);
  const passed = (angle: number) => ((((angle - start) * (sweep ? 1 : -1)) % round) + round) % round;
  const whole = passed(Math.atan2(toY / flat - middleY, toX - middleX));
  return [0, 1, 2, 3]
    .map((quarter) => (quarter * Math.PI) / 2)
    .filter((angle) => passed(angle) <= whole)
    .map((angle) => [middleX + r * Math.cos(angle), (middleY + r * Math.sin(angle)) * flat]);
}

function curvePoints(ends: readonly Point[]): Point[] {
  return [1, 2, 3, 4, 5, 6, 7].map((step) => {
    let points = ends;
    while (points.length > 1) {
      points = points.slice(1).map(([x, y], i): Point => [
        points[i][0] + ((x - points[i][0]) * step) / 8,
        points[i][1] + ((y - points[i][1]) * step) / 8,
      ]);
    }
    return points[0];
  });
}

function pathPoints(d: string): Point[] {
  const points: Point[] = [];
  let at: Point = [0, 0];
  let start = at;
  let bend: { name: string; point: Point } | null = null;
  for (const [, letter, rest] of d.matchAll(COMMAND_RE)) {
    const name = letter.toLowerCase();
    if (name === "z") {
      at = start;
      bend = null;
      continue;
    }
    const numbers = name === "a" ? Array.from(rest.matchAll(ARC_RE), ([, ...arc]) => arc.map(Number)).flat() : numbersIn(rest);
    const size = NUMBERS_IN_COMMAND[name];
    for (let i = 0; i + size <= numbers.length; i += size) {
      const from = at;
      const [baseX, baseY] = letter === name ? from : [0, 0];
      const step = numbers.slice(i, i + size);
      const pairs = name === "a" ? [step.slice(5)] : name === "h" || name === "v" ? [] : step.flatMap((_, j) => (j % 2 ? [] : [step.slice(j, j + 2)]));
      const steps = pairs.map(([x, y]): Point => [baseX + x, baseY + y]);
      if (name === "h") at = [baseX + step[0], from[1]];
      else if (name === "v") at = [from[0], baseY + step[0]];
      else at = steps[steps.length - 1];
      if (name === "a") points.push(...arcPoints(from, [...step.slice(0, 5), ...at]));
      if (name === "s" || name === "t") {
        // The first bend of these mirrors the last one of the curve before.
        const family = name === "s" ? /[cs]/ : /[qt]/;
        const known: Point = bend && family.test(bend.name) ? bend.point : from;
        steps.unshift([2 * from[0] - known[0], 2 * from[1] - known[1]]);
      }
      const curved = /[csqt]/.test(name);
      if (curved) points.push(...curvePoints([from, ...steps]));
      bend = curved ? { name, point: steps[steps.length - 2] } : null;
      points.push(at);
      if (name === "m" && i === 0) start = at;
    }
  }
  return points;
}

function pointsOf(shape: Element, textWidth: TextWidth): Point[] {
  const get = (name: string, whole = WIDE) => {
    const [value = 0] = numbersIn(shape.getAttribute(name));
    return shape.getAttribute(name)?.includes("%") ? (value * whole) / 100 : value;
  };
  const around = (rx: number, ry: number): Point[] => {
    const [x, y] = [get("cx"), get("cy", HIGH)];
    return [[x - rx, y - ry], [x + rx, y + ry]];
  };
  switch (shape.localName) {
    case "path":
      return pathPoints(shape.getAttribute("d") ?? "");
    case "rect":
    case "image":
    case "svg": {
      const [x, y] = [get("x"), get("y", HIGH)];
      return [[x, y], [x + get("width"), y + get("height", HIGH)]];
    }
    case "circle":
      return around(get("r"), get("r"));
    case "ellipse":
      return around(get("rx"), get("ry", HIGH));
    case "line":
      return [[get("x1"), get("y1", HIGH)], [get("x2"), get("y2", HIGH)]];
    case "polygon":
    case "polyline": {
      const all = numbersIn(shape.getAttribute("points"));
      return all.flatMap((x, i): Point[] => (i % 2 === 0 && i + 1 < all.length ? [[x, all[i + 1]]] : []));
    }
    case "text": {
      const size = numbersIn(inherited(shape, "font-size"))[0] || 16;
      const width = textWidth((shape.textContent ?? "").trim(), size);
      const anchor = inherited(shape, "text-anchor");
      const x = get("x") - (anchor === "middle" ? width / 2 : anchor === "end" ? width : 0);
      const y = get("y", HIGH) + (/middle|central/.test(inherited(shape, "dominant-baseline") ?? "") ? size * 0.35 : 0);
      return [[x, y - size * 0.75], [x + width, y]];
    }
    default:
      return [];
  }
}

function placeIn(shape: Element, outer: Place): Place {
  let [scaleX, scaleY, x, y] = outer;
  for (const [, name, inside] of (shape.getAttribute("transform") ?? "").matchAll(MOVE_RE)) {
    const [first = 0, second] = numbersIn(inside);
    if (name.toLowerCase() === "scale") {
      scaleX *= first;
      scaleY *= second ?? first;
    } else {
      x += first * scaleX;
      y += (second ?? 0) * scaleY;
    }
  }
  return [scaleX, scaleY, x, y];
}

const isMoved = (shape: Element) =>
  elementsOf(shape).some(
    (child) =>
      child.localName === "animateMotion" ||
      (child.localName === "animateTransform" && child.getAttribute("type") !== "rotate") ||
      (child.localName === "animate" && PLACE_NAME_RE.test(child.getAttribute("attributeName") ?? "")),
  );

/** What can be seen of the shapes, or null if that can't be told from their numbers alone. */
function seenOf(shapes: readonly Element[], outer: Place, moved: boolean, textWidth: TextWidth): Seen[] | null {
  const all: Seen[] = [];
  for (const shape of shapes) {
    const turned = /rotate|matrix|skew/i.test(shape.getAttribute("transform") ?? "");
    // A class or a style of its own may move it.
    const styled = shape.getAttribute("class") || /transform|translate|animation/i.test(shape.getAttribute("style") ?? "");
    if (turned || styled || shape.localName === "use" || shape.getAttribute("clip-path") || shape.getAttribute("mask")) return null;
    const place = placeIn(shape, outer);
    const moves = moved || isMoved(shape);
    if (shape.localName === "g") {
      const inner = seenOf(elementsOf(shape), place, moves, textWidth);
      if (!inner) return null;
      for (const one of inner) all.push(one);
      continue;
    }
    const points = pointsOf(shape, textWidth).map(([x, y]): Point => [x * place[0] + place[2], y * place[1] + place[3]]);
    const bounds = boundsOf(points);
    if (bounds.every(Number.isFinite)) all.push({ bounds, moves });
  }
  return all;
}

/**
 * What the picture in a box shows: the 100 by 60 that the guide gives it. Small models often draw
 * beside that space, where nobody would see it, so then it is the same shape around what they drew.
 */
export function pictureSpace(shapes: Element[], textWidth: TextWidth): string {
  const all = seenOf(shapes, [1, 1, 0, 0], false, textWidth);
  if (!all?.length) return AS_GIVEN;
  let background = false;
  const seen = all.flatMap(({ moves, bounds }): Bounds[] => {
    const [left, top, right, bottom] = bounds;
    // A background may be larger than the space.
    const covers = left <= 0 && top <= 0 && right >= WIDE && bottom >= HIGH;
    background ||= covers;
    if (covers) return [];
    if (!moves) return [bounds];
    // What moves may come in from outside, so only its part inside counts.
    const inside: Bounds = [Math.max(left, 0), Math.max(top, 0), Math.min(right, WIDE), Math.min(bottom, HIGH)];
    return inside[0] < inside[2] && inside[1] < inside[3] ? [inside] : [];
  });
  if (!seen.length && background) return AS_GIVEN;
  const corners = (seen.length ? seen : all.map(({ bounds }) => bounds)).flatMap(
    ([left, top, right, bottom]): Point[] => [[left, top], [right, bottom]],
  );
  const [left, top, right, bottom] = boundsOf(corners);
  if (left >= -SLACK && top >= -SLACK && right <= WIDE + SLACK && bottom <= HIGH + SLACK) return AS_GIVEN;
  const scale = Math.max(1, (right - left + MARGIN * 2) / WIDE, (bottom - top + MARGIN * 2) / HIGH);
  const [width, height] = [WIDE * scale, HIGH * scale];
  const space = [(left + right - width) / 2, (top + bottom - height) / 2, width, height];
  return space.map((number) => Math.round(number * 10) / 10).join(" ");
}
