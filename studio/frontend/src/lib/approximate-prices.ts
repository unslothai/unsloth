// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Root, RootContent } from "mdast";

// GFM reads ~$15–~$25 as a deletion of "$15–". Both single tildes must
// introduce prices, including dollars escaped by LaTeX preprocessing.
const startsPrice = (source: string, offset: number) =>
  /^~\\?\p{Sc}\d/u.test(source.slice(offset, offset + 5));

export function restoreApproximatePrices(tree: Root, source: string): void {
  if (!source.includes("~")) return;
  const parents: { children: RootContent[] }[] = [tree];
  for (const parent of parents) {
    parent.children = parent.children.flatMap((node): RootContent[] => {
      if (node.type === "delete" && node.position) {
        const { start, end } = node.position;
        // A range or a parenthesized total, never an adjacent correction (~$45~$30).
        if (
          start.line === end.line &&
          start.offset !== undefined &&
          end.offset !== undefined &&
          /[-–—(]/.test(source[end.offset - 2]) &&
          startsPrice(source, start.offset) &&
          startsPrice(source, end.offset - 1)
        ) {
          return [
            { type: "text", value: "~" },
            ...node.children,
            { type: "text", value: "~" },
          ];
        }
      }
      if ("children" in node) parents.push(node);
      return [node];
    });
  }
}
