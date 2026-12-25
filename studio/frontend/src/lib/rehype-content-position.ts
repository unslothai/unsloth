// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Element, Root, RootContent } from "hast";
import type { Plugin } from "unified";

// Above every highlighted code length; longer strings (inline images) are sampled.
const MAX_HASHED_CHARACTERS = 1 << 18;

function mixText(hash: number, text: string): number {
  let mixed = Math.imul(hash ^ text.length, 16777619);
  const step = Math.ceil(text.length / MAX_HASHED_CHARACTERS) || 1;
  for (let index = 0; index < text.length; index += step) {
    mixed = Math.imul(mixed ^ text.charCodeAt(index), 16777619);
  }
  return mixed;
}

function mixElement(hash: number, element: Element): number {
  const { start, end } = element.position ?? {};
  let mixed = mixText(end?.column ?? 0, element.tagName);
  for (const name in element.properties) {
    mixed = mixText(mixText(mixed, name), String(element.properties[name]));
  }
  mixed = mixChildren(mixed, element.children);
  element.position = {
    start: start ?? { line: 0, column: 0 },
    end: { line: end?.line ?? 0, column: mixed },
  };
  return Math.imul(hash ^ mixed, 16777619);
}

function mixChildren(hash: number, children: RootContent[]): number {
  let mixed = hash;
  for (const child of children) {
    if (child.type === "element") mixed = mixElement(mixed, child);
    else if (child.type === "text") mixed = mixText(mixed, child.value);
  }
  return mixed;
}

/**
 * Streamdown's memoised elements re-render only when their source position changes; two without one
 * (the footnotes section) count as equal. Folding the content into the position makes the comparison
 * see content that changes in place. Runs last: the position is no longer real.
 */
export const rehypeContentPosition: Plugin<[], Root> =
  function rehypeContentPosition() {
    return (tree) => {
      mixChildren(0, tree.children);
    };
  };
