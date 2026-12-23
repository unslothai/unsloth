// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Remark steps for Markdown a person typed as a chat message, which is prose first and a document second. */
import type { Nodes, Parent, PhrasingContent, Root, RootContent } from "mdast";

function brokenLines(value: string): PhrasingContent[] {
  return value.split(/\r?\n|\r/).flatMap((line, index): PhrasingContent[] => [
    ...(index > 0 ? [{ type: "break" } as const] : []),
    ...(line ? [{ type: "text", value: line } as const] : []),
  ]);
}

function mapChildren(node: Nodes, map: (child: RootContent, parent: Parent) => RootContent[]): void {
  if (!("children" in node)) return;
  const parent = node as Parent;
  parent.children = parent.children.flatMap((child) => {
    mapChildren(child, map);
    return map(child, parent);
  });
}

/** Shift+Enter is a line break to the person who typed it; Markdown alone would join the lines. */
export function remarkTypedLineBreaks() {
  return (tree: Root): void =>
    mapChildren(tree, (child) => (child.type === "text" ? brokenLines(child.value) : [child]));
}

const FLOW_PARENTS = new Set(["root", "blockquote", "listItem", "footnoteDefinition"]);

/** Typed HTML stays readable text: rendered, its tags would vanish from the message. */
export function remarkLiteralHtml() {
  return (tree: Root): void =>
    mapChildren(tree, (child, parent) => {
      if (child.type !== "html") return [child];
      if (!FLOW_PARENTS.has(parent.type)) return [{ type: "text", value: child.value }];
      // A pasted snippet keeps its indentation.
      if (child.value.includes("\n")) return [{ type: "code", lang: "html", value: child.value }];
      return [{ type: "paragraph", children: [{ type: "text", value: child.value }] }];
    });
}
