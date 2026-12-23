// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Remark steps for Markdown a person typed as a chat message, which is prose first and a document second. */
import type { Html, Nodes, Parent, PhrasingContent, Root, RootContent } from "mdast";
import { fromMarkdown } from "mdast-util-from-markdown";
import { gfmFromMarkdown } from "mdast-util-gfm";
import { gfm } from "micromark-extension-gfm";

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

const HELD_HTML = /<typed-html v="([^"]*)">|<!--typed-html ([^>]*)-->/g;

const encode = (html: string): string =>
  html.replace(/[^A-Za-z0-9]/g, (unit) => `_${unit.charCodeAt(0).toString(16).padStart(4, "0")}`);
const decode = (held: string): string =>
  held.replace(/_([0-9a-f]{4})/g, (_, code: string) => String.fromCharCode(Number.parseInt(code, 16)));
const release = (value: string): string =>
  value.replace(HELD_HTML, (_, inline?: string, flow?: string) => decode(inline ?? flow ?? ""));

/** The LaTeX pass writes Markdown escapes, which would show in HTML kept as text. This hides each piece of HTML from
 *  it in a stand-in that parses the same way: a tag inside a line, a comment for a block. `remarkLiteralHtml` undoes it. */
export function holdTypedHtml(markdown: string): string {
  if (!markdown.includes("<") || !/[$\\]/.test(markdown)) return markdown;
  const found: { node: Html; flow: boolean }[] = [];
  const visit = (node: Nodes): void => {
    if (!("children" in node)) return;
    for (const child of node.children) {
      if (child.type === "html") found.push({ node: child, flow: FLOW_PARENTS.has(node.type) });
      else visit(child);
    }
  };
  visit(fromMarkdown(markdown, { extensions: [gfm()], mdastExtensions: [gfmFromMarkdown()] }));
  const parts: string[] = [];
  let last = 0;
  for (const { node, flow } of found) {
    const start = node.position?.start.offset;
    const end = node.position?.end.offset;
    if (start === undefined || end === undefined) continue;
    const held = encode(node.value);
    parts.push(markdown.slice(last, start), flow ? `<!--typed-html ${held}-->` : `<typed-html v="${held}">`);
    last = end;
  }
  parts.push(markdown.slice(last));
  return parts.join("");
}

/** A `<` pair inside a formula reads as a tag to the hold above. */
function releaseInMath(node: unknown): void {
  const { value, children } = node as { value?: string; children?: unknown[] };
  if (typeof value === "string") (node as { value: string }).value = release(value);
  children?.forEach(releaseInMath);
}

/** Typed HTML stays readable text: rendered, its tags would vanish from the message. */
export function remarkLiteralHtml() {
  return (tree: Root): void =>
    mapChildren(tree, (child, parent) => {
      if (child.type === "math" || child.type === "inlineMath") {
        releaseInMath(child);
        (child.data?.hChildren ?? []).forEach(releaseInMath);
        return [child];
      }
      if (child.type !== "html") return [child];
      const value = release(child.value);
      if (!FLOW_PARENTS.has(parent.type)) return [{ type: "text", value }];
      // A pasted snippet keeps its indentation.
      if (value.includes("\n")) return [{ type: "code", lang: "html", value }];
      return [{ type: "paragraph", children: [{ type: "text", value }] }];
    });
}
