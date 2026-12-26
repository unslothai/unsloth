// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Element, ElementContent, Root, RootContent } from "hast";
import type { Plugin } from "unified";

const elements = (nodes: (RootContent | ElementContent)[]): Element[] =>
  nodes.filter((node): node is Element => node.type === "element");

// Streamdown redraws an element only when its source position changes. The notes section and its
// list have none, so a streamed note stayed at its first words.
export const rehypeFootnotePosition: Plugin<[], Root> =
  function rehypeFootnotePosition() {
    return (tree) => {
      for (const section of elements(tree.children)) {
        if (section.properties.dataFootnotes === undefined) continue;
        for (const list of elements(section.children)) {
          // Notes follow their references, so the one still growing need not be last.
          const notes = elements(list.children)
            .flatMap((note) => note.position ?? [])
            .sort((a, b) => (a.end.offset ?? 0) - (b.end.offset ?? 0));
          const last = notes.at(-1);
          if (list.tagName === "ol" && last) {
            section.position = list.position = last;
          }
        }
      }
    };
  };
