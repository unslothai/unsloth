// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Element, Root } from "hast";
import type { Plugin } from "unified";

/** Streamdown renders nested fences and indented code through its Markdown pipeline. */
export const rehypeChatSnippets: Plugin<[], Root> =
  function rehypeChatSnippets() {
    return (tree, file) => {
      const markdown = String(file.value);
      if (!/```|~~~| {4}|\t/.test(markdown)) return;
      function mark(node: Element | Root): void {
        node.children.forEach((child, index) => {
          if (child.type !== "element") return;
          if (child.tagName !== "pre") {
            mark(child);
            return;
          }
          const offset = child.position?.start.offset;
          const code = child.children[0];
          const body =
            code?.type === "element" && code.tagName === "code"
              ? code.children[0]
              : null;
          // Raw HTML and display math also produce <pre>, but are not Markdown code blocks.
          if (
            offset !== undefined &&
            /[ `~\t]/.test(markdown[offset] ?? "") &&
            body?.type === "text" &&
            /\S/.test(body.value)
          ) {
            node.children[index] = {
              type: "element",
              tagName: "div",
              properties: { dataChatSnippet: "" },
              children: [child],
            };
          }
        });
      }
      mark(tree);
    };
  };

export function findChatSnippetTarget(
  message: HTMLElement,
  partIndex: number,
  blockIndex: number,
  blockCount: number,
): HTMLElement | null {
  const part = message.querySelector<HTMLElement>(
    `[data-chat-text-part="${partIndex}"]`,
  );
  if (!part) return null;
  const blocks = part.querySelectorAll<HTMLElement>("[data-chat-snippet]");
  // A fallback renderer may show fewer blocks. Keep the containing text in view until it resolves.
  return blocks.length === blockCount ? (blocks[blockIndex] ?? part) : part;
}
