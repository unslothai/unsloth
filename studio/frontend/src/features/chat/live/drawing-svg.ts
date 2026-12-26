// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The repair: from what the model wrote to an <svg> that a browser shows whole.

import { layOut } from "./drawing-layout.ts";

export const SVG_NS = "http://www.w3.org/2000/svg";
const XMLNS_NS = "http://www.w3.org/2000/xmlns/";
const KNOWN_PREFIX_NS = new Set([
  XMLNS_NS,
  "http://www.w3.org/1999/xlink",
  "http://www.w3.org/XML/1998/namespace",
]);

export type Drawing = {
  /** The repaired outer <svg>, at the root of its own document. Shared, so work on a copy. */
  svg: Element;
  viewBox: readonly [x: number, y: number, width: number, height: number];
  /** In pixels: as wide as the viewBox, or wider if the model wants it larger. */
  width: number;
};
/** Why a drawing can't be shown: nobody can read it, or a part of it would be missing. */
export type DrawingFault = "unreadable" | "hiddenPart";

const HTML_NAMES = "b|i|u|br|sub|sup|span|p|div|strong|em|small|code|ul|li";
const HTML_NAME_RE = new RegExp(`^(?:${HTML_NAMES})$`, "i");
const ATTRIBUTES = `(?:"[^"]*"|'[^']*'|[^"'<>])*`;
const HTML_TAG_RE = new RegExp(`</?(${HTML_NAMES})(?=[\\s/>])${ATTRIBUTES}>`, "gi");
const SVG_TAG_RE = new RegExp(`<svg(?=[\\s/>])${ATTRIBUTES}>`, "i");
const WHOLE_TAG_RE = new RegExp(`^<${ATTRIBUTES}>`);
const NAME_RE = /^[a-z_][\w.-]*$/i;
// XML refuses them.
// eslint-disable-next-line no-control-regex
const CONTROL_RE = /[\u0000-\u0008\u000b\u000c\u000e-\u001f]/g;
const SHAPES = new Set(
  "path rect circle ellipse line polyline polygon image use g text".split(" "),
);
const LENGTH_RE = /^\s*\+?((?:\d+(?:\.\d+)?|\.\d+)(?:e[+-]?\d+)?)(px|pt|pc|in|cm|mm|q)?\s*$/i;
const PX: Record<string, number> = {
  px: 1, pt: 96 / 72, pc: 16, in: 96, cm: 96 / 2.54, mm: 96 / 25.4, q: 96 / 101.6,
};

export function elementsIn(node: Element | Document): Element[] {
  return Array.from(node.getElementsByTagName("*"));
}

function outerSvg(doc: Document | undefined): Element | null {
  if (!doc || doc.getElementsByTagName("parsererror").length > 0) return null;
  const root = doc.documentElement;
  return root?.localName === "svg" && root.namespaceURI === SVG_NS ? root : null;
}

function readXml(source: string): Element | null {
  // Without its namespace a browser draws nothing.
  const named = source.replace(SVG_TAG_RE, (tag) =>
    /\sxmlns\s*=/i.test(tag) ? tag : `<svg xmlns="${SVG_NS}"${tag.slice(4)}`,
  );
  try {
    return outerSvg(new DOMParser().parseFromString(named, "image/svg+xml"));
  } catch {
    return null;
  }
}

/** The forgiving way. What the HTML parser leaves in the tree can still be no XML, so that goes. */
function readHtml(source: string): Element | null {
  const plain = source
    .replace(/<!--[\s\S]*?(?:-->|$)/g, "")
    // Inside an <svg> these tags would end it.
    .replace(HTML_TAG_RE, (_tag, name: string) => (/^br$/i.test(name) ? " " : ""));
  try {
    const doc = new DOMParser().parseFromString(plain, "text/html");
    const svg = doc.getElementsByTagName("svg")[0];
    if (svg?.namespaceURI !== SVG_NS) return null;
    for (const element of [svg, ...elementsIn(svg)]) {
      if (!NAME_RE.test(element.localName)) {
        element.parentNode?.removeChild(element);
        continue;
      }
      for (const { name, namespaceURI } of Array.from(element.attributes)) {
        if (!NAME_RE.test(name) && !KNOWN_PREFIX_NS.has(namespaceURI ?? "")) element.removeAttribute(name);
      }
    }
    svg.setAttributeNS(XMLNS_NS, "xmlns", SVG_NS);
    return svg;
  } catch {
    return null;
  }
}

/** No browser draws HTML tags in a label, so their text takes their place. */
function unwrapHtml(svg: Element): void {
  for (const element of elementsIn(svg)) {
    const parent = element.parentNode;
    if (!parent || element.namespaceURI !== SVG_NS || !HTML_NAME_RE.test(element.localName)) continue;
    if (/^br$/i.test(element.localName)) {
      parent.insertBefore((element.ownerDocument as Document).createTextNode(" "), element);
    }
    while (element.firstChild) parent.insertBefore(element.firstChild, element);
    parent.removeChild(element);
  }
}

function isInside(element: Element, outer: Element): boolean {
  for (let node: Node | null = element; node; node = node.parentNode) if (node === outer) return true;
  return false;
}

/** Whether a shape stands inside another shape or outside the drawing, where nobody would see it. */
function hidesPart(svg: Element): boolean {
  return elementsIn(svg.ownerDocument as Document).some((element) => {
    const name = element.localName.toLowerCase();
    // Outside an <svg>, the HTML parser turns <image> into <img>.
    if (!isInside(element, svg)) return SHAPES.has(name) || name === "img";
    if (!SHAPES.has(name)) return false;
    for (let up = element.parentNode as Element | null; up && up !== svg; up = up.parentNode as Element | null) {
      if (up.localName !== "g" && SHAPES.has(up.localName)) return true;
    }
    return false;
  });
}

function pixels(value: string | null): number | null {
  const [, amount, unit = "px"] = LENGTH_RE.exec(value ?? "") ?? [];
  const size = Number(amount) * PX[unit.toLowerCase()];
  return size > 0 && Number.isFinite(size) ? size : null;
}

export function viewBoxOf(svg: Element): Drawing["viewBox"] {
  const written = Array.from(svg.attributes).find(({ name }) => name.toLowerCase() === "viewbox")?.value;
  const box = written?.trim().split(/[\s,]+/).map(Number) ?? [];
  if (box.length === 4 && box.every(Number.isFinite) && box[2] > 0 && box[3] > 0) {
    return box as unknown as Drawing["viewBox"];
  }
  // The browser's own default size.
  return [0, 0, pixels(svg.getAttribute("width")) ?? 300, pixels(svg.getAttribute("height")) ?? 150];
}

/** A size smaller than the viewBox doesn't count. */
function widthOf(svg: Element, [, , width, height]: Drawing["viewBox"]): number {
  const wide = pixels(svg.getAttribute("width")) ?? Number.POSITIVE_INFINITY;
  const high = pixels(svg.getAttribute("height")) ?? Number.POSITIVE_INFINITY;
  const wanted = Math.min(wide, (high * width) / height);
  return Number.isFinite(wanted) ? Math.max(wanted, width) : width;
}

/** While it's being written, the drawing so far: without a half-finished tag at its end. */
function withoutLastTag(source: string): string {
  const last = source.lastIndexOf("<");
  return last === -1 || WHOLE_TAG_RE.test(source.slice(last)) ? source : source.slice(0, last);
}

/**
 * A correct drawing stays as it is, apart from HTML tags in its labels and what Studio lays out. While it is still being
 * written, "unreadable" only means that there is nothing to show yet.
 */
export function readDrawing(source: string, writing = false): Drawing | DrawingFault {
  const clean = source.replace(CONTROL_RE, "");
  const svg = readXml(clean) ?? readHtml(writing ? withoutLastTag(clean) : clean);
  if (!svg) return "unreadable";
  unwrapHtml(svg);
  if (!writing && hidesPart(svg)) return "hiddenPart";
  const viewBox = layOut(svg, viewBoxOf(svg), writing);
  const width = widthOf(svg, viewBox);
  svg.setAttribute("viewBox", viewBox.join(" "));
  svg.setAttribute("width", String(width));
  svg.setAttribute("height", String((width * viewBox[3]) / viewBox[2]));
  // A size of its own in a style would win over these.
  const style = svg.getAttribute("style");
  if (style) {
    svg.setAttribute("style", style.replace(/(^|;)\s*(?:min-|max-)?(?:width|height)\s*:[^;]*/gi, "$1"));
  }
  const doc = (svg.ownerDocument as Document).implementation.createDocument(null, null);
  return { svg: doc.appendChild(doc.importNode(svg, true)), viewBox, width };
}
