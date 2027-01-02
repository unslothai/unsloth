// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Nodes, Parent, PhrasingContent, Root, RootContent } from "mdast";
import { fromMarkdown } from "mdast-util-from-markdown";
import { gfmFromMarkdown } from "mdast-util-gfm";
import { mathFromMarkdown } from "mdast-util-math";
import { gfm } from "micromark-extension-gfm";
import { math } from "micromark-extension-math";
import { restoreApproximatePrices } from "./approximate-prices.ts";
import { preprocessLaTeX } from "./latex.ts";
import type { TextEdit } from "./text-edits.ts";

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

/** Markdown would join Shift+Enter lines. */
export function remarkTypedLineBreaks() {
  return (tree: Root, file: { toString(): string }): void => {
    restoreApproximatePrices(tree, String(file));
    mapChildren(tree, (child) =>
      child.type === "text" && /[\r\n]/.test(child.value) ? brokenLines(child.value) : [child],
    );
  };
}

const FLOW_PARENTS = new Set(["root", "blockquote", "listItem", "footnoteDefinition"]);

function afterEdits(edits: TextEdit[]) {
  let next = 0;
  let shift = 0;
  return (offset: number | undefined) => {
    if (offset === undefined) return;
    while (next < edits.length && edits[next][1] <= offset) {
      const [start, end, length] = edits[next++];
      shift += length - (end - start);
    }
    // An edit across the offset cannot be split.
    if (next < edits.length && edits[next][0] < offset) return;
    return offset + shift;
  };
}

// Dollars read as in the draft; HTML stays as typed.
export function preprocessSentLaTeX(text: string): string {
  if (!text.includes("<")) return preprocessLaTeX(text);
  const passes: TextEdit[][] = [];
  const rendered = preprocessLaTeX(text, false, passes);
  if (rendered === text) return text;

  // "<" in math must not start an HTML block.
  const parts: string[] = [];
  let last = 0;
  for (const [start, end] of passes[0]) {
    parts.push(text.slice(last, start), text.slice(start, end).replaceAll("<", " "));
    last = end;
  }
  parts.push(text.slice(last));
  const tree = fromMarkdown(parts.join(""), {
    extensions: [gfm(), math({ singleDollarTextMath: false })],
    mdastExtensions: [gfmFromMarkdown(), mathFromMarkdown()],
  });
  const [delimiters, dollars] = passes.map(afterEdits);
  const output: string[] = [];
  last = 0;
  const visit = (node: Nodes): void => {
    if ("children" in node) node.children.forEach(visit);
    if (node.type !== "html" || !/[$\\]/.test(node.value)) return;
    const start = node.position?.start.offset;
    const end = node.position?.end.offset;
    if (start === undefined || end === undefined) return;
    const from = dollars(delimiters(start));
    const to = dollars(delimiters(end));
    if (from === undefined || to === undefined) return;
    output.push(rendered.slice(last, from), text.slice(start, end));
    last = to;
  };
  visit(tree);
  output.push(rendered.slice(last));
  return output.join("");
}

export function remarkLiteralHtml() {
  return (tree: Root): void =>
    mapChildren(tree, (child, parent) => {
      if (child.type !== "html") return [child];
      const { value } = child;
      if (!FLOW_PARENTS.has(parent.type)) return [{ type: "text", value }];
      if (value.includes("\n")) return [{ type: "code", lang: "html", value }];
      return [{ type: "paragraph", children: [{ type: "text", value }] }];
    });
}

export const TYPED_MARKDOWN_CLASS = "typed-markdown";

/** Footnotes repeat across messages; ids get an extra `user-content-`. */
export function scrollToFootnote(link: Element, href: string): boolean {
  if (!/^#user-content-fn(?:ref)?-/.test(href)) return false;
  const id = href.slice(1);
  const message = link.closest(`.${TYPED_MARKDOWN_CLASS}`);
  const targets = message?.querySelectorAll<HTMLElement>("[id]") ?? [];
  const element = [...targets].find((target) => target.id === `user-content-${id}`);
  if (!element) return false;
  // Without the attribute, focus() does nothing.
  if (element.tabIndex < 0) element.tabIndex = -1;
  element.focus({ preventScroll: true });
  element.scrollIntoView({ block: "nearest" });
  return true;
}
