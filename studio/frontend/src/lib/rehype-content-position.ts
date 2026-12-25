// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Element, Root, RootContent } from "hast";
import type { Plugin } from "unified";

// Longer strings (code, inline images) are sampled, so a render stays cheap.
const MAX_HASHED_CHARACTERS = 4096;

function mixText(hash: number, text: string): number {
  let mixed = Math.imul(hash ^ text.length, 16777619);
  const step = Math.ceil(text.length / MAX_HASHED_CHARACTERS) || 1;
  for (let index = 0; index < text.length; index += step) {
    mixed = Math.imul(mixed ^ text.charCodeAt(index), 16777619);
  }
  return mixed;
}

function mixElement(hash: number, element: Element): number {
  let mixed = mixText(hash, element.tagName);
  for (const name in element.properties) {
    mixed = mixText(mixText(mixed, name), String(element.properties[name]));
  }
  // The parent's hash includes every child's, so a change below reaches the top.
  const { start, end } = element.position ?? {};
  const content = mixChildren(end?.column ?? 0, element.children);
  element.position = {
    start: start ?? { line: 0, column: 0 },
    end: { line: end?.line ?? 0, column: content },
  };
  return Math.imul(mixed ^ content, 16777619);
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
 * Streamdown's memoised elements re-render only when their source position changes, and two elements
 * without a position count as equal. Generated ones (the footnotes section) then keep the text they
 * mounted with, as do elements whose content changes in place (a list turning loose). Folding the
 * content into the position makes the comparison see both. Runs last: the position is no longer real.
 */
export const rehypeContentPosition: Plugin<[], Root> =
  function rehypeContentPosition() {
    return (tree) => {
      mixChildren(0, tree.children);
    };
  };
