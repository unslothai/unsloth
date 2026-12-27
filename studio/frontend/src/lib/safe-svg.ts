// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const SVG_NS = "http://www.w3.org/2000/svg";
const REFUSED_ELEMENTS = new Set(
  ["script", "foreignobject", "iframe", "embed", "object", "parsererror"],
);
const LINK_ATTRIBUTES = new Set(["href", "src", "to", "from", "by", "values"]);

function isRefused({ name, localName, value }: Attr): boolean {
  if (name.toLowerCase().startsWith("on")) return true;
  if (!LINK_ATTRIBUTES.has((localName ?? name).toLowerCase())) return false;
  return /(?:^|;)javascript:/i.test(value.replace(/[\s\p{Cc}]+/gu, ""));
}

export function safeSvg(
  source: string,
  parser: Pick<DOMParser, "parseFromString">,
): string | null {
  // Strip XML declaration: unneeded for data URIs and breaks some renderers.
  const svg = source.replace(/^\s*<\?xml[^?]*\?>\s*/i, "");
  const doc = parser.parseFromString(svg, "image/svg+xml");
  const root = doc.documentElement;
  if (root?.localName !== "svg" || root.namespaceURI !== SVG_NS) return null;
  const harmless = Array.from(doc.getElementsByTagName("*")).every(
    (element) =>
      !REFUSED_ELEMENTS.has(element.localName.toLowerCase()) &&
      !Array.from(element.attributes).some(isRefused),
  );
  return harmless ? svg : null;
}

const RUNS = new Set(["script", "iframe", "frame", "embed", "object", "meta", "base"]);

/** Takes out what could run once a drawing is a file of its own. Words in a foreignObject stay. */
export function removeCode(svg: Element): void {
  for (const element of [svg, ...Array.from(svg.getElementsByTagName("*"))]) {
    if (RUNS.has(element.localName.toLowerCase())) {
      element.parentNode?.removeChild(element);
      continue;
    }
    for (const attribute of Array.from(element.attributes)) {
      const value = attribute.value.replace(/[\s\p{Cc}]+/gu, "");
      if (/^on/i.test(attribute.name) || /(?:^|;)javascript:/i.test(value)) element.removeAttributeNode(attribute);
    }
  }
}
