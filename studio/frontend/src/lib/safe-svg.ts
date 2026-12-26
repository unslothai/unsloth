// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

const SVG_NS = "http://www.w3.org/2000/svg";
// The last one is how a browser reports broken XML.
const REFUSED_ELEMENTS = new Set(
  ["script", "foreignobject", "iframe", "embed", "object", "parsererror"],
);
// Where a link can stand, also one that an animation puts in.
const LINK_ATTRIBUTES = new Set(["href", "src", "to", "from", "by", "values"]);

function isRefused({ name, localName, value }: Attr): boolean {
  if (name.toLowerCase().startsWith("on")) return true;
  if (!LINK_ATTRIBUTES.has((localName ?? name).toLowerCase())) return false;
  // Browsers skip white space and control characters in front of a link and inside its scheme.
  return /(?:^|;)javascript:/i.test(value.replace(/[\s\p{Cc}]+/gu, ""));
}

/**
 * The source of a drawing without its XML line, or null if it could run code or isn't a drawing in
 * valid XML. It is read rather than searched, so a label such as "Conductance = 0.5 S" is just text.
 */
export function safeSvg(
  source: string,
  parser: Pick<DOMParser, "parseFromString">,
): string | null {
  // Unneeded for data URIs, and it breaks some renderers.
  const svg = source.replace(/^\s*<\?xml[^?]*\?>\s*/i, "");
  const doc = parser.parseFromString(svg, "image/svg+xml");
  // Without its namespace a browser shows a broken image.
  const root = doc.documentElement;
  if (root?.localName !== "svg" || root.namespaceURI !== SVG_NS) return null;
  const harmless = Array.from(doc.getElementsByTagName("*")).every(
    (element) =>
      !REFUSED_ELEMENTS.has(element.localName.toLowerCase()) &&
      !Array.from(element.attributes).some(isRefused),
  );
  return harmless ? svg : null;
}
