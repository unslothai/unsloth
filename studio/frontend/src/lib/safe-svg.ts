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
