// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Root, RootContent } from "mdast";
import { defaultRemarkPlugins } from "streamdown";
import { restoreApproximatePrices } from "./approximate-prices.ts";

// These already end their line on the page.
const ENDS_LINE = /^<(?:br\s*\/?|\/search-image)>$/i;

function endsLine(node?: RootContent): boolean {
  if (node && "children" in node) return endsLine(node.children.at(-1));
  return node?.type === "html" && ENDS_LINE.test(node.value);
}

function lines(text: string, before?: RootContent): RootContent[] {
  return (endsLine(before) ? text.replace(/^\r?\n/, "") : text)
    .split(/\r?\n/)
    .flatMap((line, index): RootContent[] => [
      ...(index > 0 ? [{ type: "break" } as const] : []),
      ...(line ? [{ type: "text", value: line } as const] : []),
    ]);
}

function remarkLineBreaks() {
  return (tree: Root, file: { toString(): string }): void => {
    restoreApproximatePrices(tree, String(file));
    const parents: { children: RootContent[] }[] = [tree];
    for (const parent of parents) {
      parent.children = parent.children.flatMap((child, index, siblings) => {
        if (child.type === "text") return lines(child.value, siblings[index - 1]);
        if ("children" in child) parents.push(child);
        return [child];
      });
    }
  };
}

export const REPLY_REMARK_PLUGINS = [
  ...Object.values(defaultRemarkPlugins),
  remarkLineBreaks,
];
