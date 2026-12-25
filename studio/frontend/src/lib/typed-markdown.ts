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

/** Typed HTML taken out of a message: `<qza>` or `<!--qza-->` stands for `html[0]`, `qzb` for `html[1]`, and so on. */
export type HeldHtml = { name: string; html: string[] };

// The LaTeX passes keep what is inside these as it is, so their tags stay recognizable.
const LITERAL_TAG = /^<(\/?)(code|pre|textarea|script|style|xmp|iframe|noembed|noframes)(?=[\s/>])\s*(\/?>$)?/i;

// Short, and only letters: the LaTeX pass tells prices and shell variables from formulas by the length of the text
// after a `$` and by its digits, lone letters and signs, and must not find any that were not typed.
const encode = (index: number): string =>
  index.toString(16).replace(/./g, (digit) => String.fromCharCode(97 + Number.parseInt(digit, 16)));
const decode = (letters: string): number =>
  Number.parseInt(letters.replace(/./g, (letter) => (letter.charCodeAt(0) - 97).toString(16)), 16);

/** `$2 <x> + 1$` compares with a variable. A tag of one letter is closed somewhere, or belongs to a type: `Vec<T>`. */
function isComparison(html: string, before: string, closed: Set<string>): boolean {
  const letter = /^<([a-z])>$/i.exec(html)?.[1];
  return !!letter && !/[a-z]/i.test(before) && !closed.has(letter.toLowerCase());
}

/** A name that is nowhere in the text, so nothing typed can be mistaken for a stand-in: `qz`, `qrq`, `qrr` and so on.
 *  Counting keeps it a few letters long whatever the text holds, and `encode` uses none of these letters. */
function unusedName(text: string): string {
  for (let count = 9; ; count += 1) {
    const name = `q${String(count).replace(/\d/g, (digit) => String.fromCharCode(113 + Number(digit)))}`;
    if (!text.includes(name)) return name;
  }
}

function standIn(html: string, flow: boolean, held: HeldHtml): string {
  const [, closing, tag, bare] = flow ? [] : (LITERAL_TAG.exec(html) ?? []);
  if (closing || bare) return html;
  const id = held.name + encode(held.html.push(html) - 1);
  if (flow) return `<!--${id}-->`;
  return tag ? `<${tag} ${id}${html.endsWith("/>") ? "/" : ""}>` : `<${id}>`;
}

const releaseFrom = ({ name, html }: HeldHtml) => {
  const standIns = new RegExp(`<(?:[a-z]+ )?${name}([a-p]+)/?>|<!--${name}([a-p]+)-->`, "gi");
  return (value: string): string =>
    html.length === 0
      ? value
      : value.replace(standIns, (typed, inline?: string, flow?: string) => html[decode(inline ?? flow ?? "")] ?? typed);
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
export function holdTypedHtml(markdown: string): { markdown: string; held: HeldHtml } {
  const held: HeldHtml = { name: "", html: [] };
  if (!markdown.includes("<") || !/[$\\]/.test(markdown)) return { markdown, held };
  held.name = unusedName(markdown.toLowerCase());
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
  const closed = new Set(Array.from(markdown.matchAll(/<\/([a-z])\s*>/gi), ([, letter]) => letter.toLowerCase()));
  const parts: string[] = [];
  let last = 0;
  for (const { node, flow } of found) {
    const start = node.position?.start.offset;
    const end = node.position?.end.offset;
    if (start === undefined || end === undefined) continue;
    const html = node.value.replaceAll(COVERED, "<");
    if (!flow && isComparison(html, markdown[start - 1] ?? "", closed)) continue;
    parts.push(markdown.slice(last, start), standIn(html, flow, held));
    last = end;
  }
  parts.push(markdown.slice(last));
  return { markdown: parts.join(""), held };
}

/** Typed HTML stays readable text: rendered, its tags would vanish from the message. `held` is what
 *  `holdTypedHtml` took out of the message. */
export function remarkLiteralHtml(held: HeldHtml) {
  const release = releaseFrom(held);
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
  const targets = message?.querySelectorAll<HTMLElement>("[id]") ?? [];
  const element = [...targets].find((target) => target.id === `user-content-${id}`);
  if (!element) return false;
  // As a link would: the next Tab goes on from there. A footnote itself takes no focus unless told to.
  if (element.tabIndex < 0) element.tabIndex = -1;
  element.focus({ preventScroll: true });
  element.scrollIntoView({ block: "nearest" });
  return true;
}
