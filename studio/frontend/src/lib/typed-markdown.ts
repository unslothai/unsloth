// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** Remark steps for Markdown a person typed as a chat message, which is prose first and a document second. */
import type { Html, Nodes, Parent, PhrasingContent, Root, RootContent } from "mdast";
import { fromMarkdown } from "mdast-util-from-markdown";
import { gfmFromMarkdown } from "mdast-util-gfm";
import { mathFromMarkdown } from "mdast-util-math";
import { gfm } from "micromark-extension-gfm";
import { math } from "micromark-extension-math";
import { latexDelimiterSpans } from "./latex.ts";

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

/** The name of this message's stand-ins, one that nothing typed in it can be mistaken for. */
export function heldHtmlName(markdown: string): string {
  let name = "typedhtml";
  while (markdown.includes(name)) name += "z";
  return name;
}

// One long word of letters: the LaTeX pass tells prices from formulas by the digits, spaces, lone
// letters and signs after a `$`, and must not find any that were not typed.
const encode = (html: string): string =>
  Array.from({ length: html.length }, (_, at) =>
    html.charCodeAt(at).toString(16).padStart(4, "0")
      .replace(/./g, (digit) => String.fromCharCode(97 + Number.parseInt(digit, 16))),
  ).join("");
const decode = (held: string): string =>
  held.replace(/[a-p]{4}/g, (unit) =>
    String.fromCharCode(
      Number.parseInt(unit.replace(/./g, (letter) => (letter.charCodeAt(0) - 97).toString(16)), 16),
    ),
  );
const releaseFrom = (name: string) => {
  const held = new RegExp(`<${name}([a-p]+)>|<!--${name}([a-p]+)-->`, "g");
  return (value: string): string =>
    value.replace(held, (_, inline?: string, flow?: string) => decode(inline ?? flow ?? ""));
};

// Same length as the `<` it covers, so positions still fit the original text.
const COVERED = "\uE000";

/** Covers each `<` in a `\[ \]` or `\( \)` formula: read as HTML, `<p> = 0` would take the closing delimiter with it. */
function coverFormulas(markdown: string): string {
  const parts: string[] = [];
  let last = 0;
  for (const [start, end] of latexDelimiterSpans(markdown)) {
    parts.push(markdown.slice(last, start), markdown.slice(start, end).replaceAll("<", COVERED));
    last = end;
  }
  parts.push(markdown.slice(last));
  return parts.join("");
}

/** The LaTeX pass writes Markdown escapes, which would show in HTML kept as text. This hides each piece of HTML from
 *  it in a stand-in that parses the same way: a tag inside a line, a comment for a block. `remarkLiteralHtml` undoes it. */
export function holdTypedHtml(markdown: string): string {
  if (!markdown.includes("<") || !/[$\\]/.test(markdown)) return markdown;
  const found: { node: Html; flow: boolean }[] = [];
  const visit = (node: Nodes): void => {
    if (!("children" in node)) return;
    // `[Vec<T>]` finds its definition by this very text.
    if (node.type === "linkReference" && node.referenceType !== "full") return;
    for (const child of node.children) {
      if (child.type === "html") found.push({ node: child, flow: FLOW_PARENTS.has(node.type) });
      else visit(child);
    }
  };
  // `$$` only: at this point a single `$` may still be a price.
  const mathOptions = { singleDollarTextMath: false };
  visit(
    fromMarkdown(coverFormulas(markdown), {
      extensions: [gfm(), math(mathOptions)],
      mdastExtensions: [gfmFromMarkdown(), mathFromMarkdown()],
    }),
  );
  const name = heldHtmlName(markdown);
  const parts: string[] = [];
  let last = 0;
  for (const { node, flow } of found) {
    const start = node.position?.start.offset;
    const end = node.position?.end.offset;
    if (start === undefined || end === undefined) continue;
    const held = encode(node.value.replaceAll(COVERED, "<"));
    parts.push(markdown.slice(last, start), flow ? `<!--${name}${held}-->` : `<${name}${held}>`);
    last = end;
  }
  parts.push(markdown.slice(last));
  return parts.join("");
}

/** Typed HTML stays readable text: rendered, its tags would vanish from the message. `name` is the message's
 *  `heldHtmlName`. */
export function remarkLiteralHtml({ name }: { name: string }) {
  const release = releaseFrom(name);
  // The LaTeX pass can turn what was held as HTML into something else: a `<` pair ends up inside a formula, or
  // the line break it adds after one makes indented code of the rest of the line.
  const releaseIn = (node: unknown): void => {
    const fields = node as Record<string, unknown>;
    for (const key of ["value", "lang", "alt"]) {
      const value = fields[key];
      if (typeof value === "string") fields[key] = release(value);
    }
    if (Array.isArray(fields.children)) fields.children.forEach(releaseIn);
  };
  return (tree: Root): void =>
    mapChildren(tree, (child, parent) => {
      if (child.type !== "html") {
        if (!("children" in child)) releaseIn(child);
        if (child.type === "math" || child.type === "inlineMath") (child.data?.hChildren ?? []).forEach(releaseIn);
        return [child];
      }
      const value = release(child.value);
      if (!FLOW_PARENTS.has(parent.type)) return [{ type: "text", value }];
      // A pasted snippet keeps its indentation.
      if (value.includes("\n")) return [{ type: "code", lang: "html", value }];
      return [{ type: "paragraph", children: [{ type: "text", value }] }];
    });
}

export const TYPED_MARKDOWN_CLASS = "typed-markdown";

/** Follows a footnote's link, or its link back, inside its own message: another message can have a footnote of the
 *  same name, and the sanitizer prefixes the ids once more than the links that point at them. */
export function scrollToFootnote(link: Element, href: string): boolean {
  if (!/^#user-content-fn(?:ref)?-/.test(href)) return false;
  const id = href.slice(1);
  const message = link.closest(`.${TYPED_MARKDOWN_CLASS}`);
  const target = [...(message?.querySelectorAll("[id]") ?? [])].find((element) => element.id === `user-content-${id}`);
  target?.scrollIntoView({ block: "nearest" });
  return target !== undefined;
}
