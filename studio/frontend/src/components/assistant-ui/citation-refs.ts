// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Element, ElementContent, Root, Text } from "hast";
import type { Nodes } from "mdast";
import { fromMarkdown } from "mdast-util-from-markdown";
import { gfmFromMarkdown } from "mdast-util-gfm";
import { mathFromMarkdown } from "mdast-util-math";
import { gfm } from "micromark-extension-gfm";
import { math } from "micromark-extension-math";
import type { Plugin } from "unified";
import { normalizeEscapedInlineMath } from "../../lib/escaped-inline-math.ts";
import { preprocessLaTeX } from "../../lib/latex.ts";
import { type TextEdit, spansBeforeEdits } from "../../lib/text-edits.ts";

export const CITATION_REF_TAG = "citation-ref";

export interface NumberedPassage {
  number: number;
  text: string;
}

// Only the reserved RAG marker can designate a source. Ordinary numbers are literal.
const SOURCE_REF = /【source:(\d{1,6})】/gi;

export function hasSourceRef(text: string): boolean {
  return /【source:\d{1,6}】/i.test(text);
}

const SENTENCE_END = /[.!?。！？।؟]["'”’)\]]*(?=\s|$)|[。！？]|\n/g;

const citedNumbers = (match: readonly (string | undefined)[]): number[] =>
  (match[1] ?? match[2] ?? "").split(/[,;]/).map(Number);

function splitSentences(text: string): string[] {
  const out: string[] = [];
  let at = 0;
  for (const match of text.matchAll(SENTENCE_END)) {
    const end = match.index + match[0].length;
    out.push(text.slice(at, end));
    at = end;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

const SKIPPED = new Set(
  `a code pre math svg script style ${CITATION_REF_TAG}`.split(" "),
);
const BLOCKS = new Set(
  "p li td th h1 h2 h3 h4 h5 h6 blockquote dd dt".split(" "),
);

export const rehypeCitationRefs: Plugin<
  [{ numbers: number[]; explicit?: boolean }],
  Root
> = function rehypeCitationRefs({ numbers }) {
  const known = new Set(numbers);
  return (tree) => {
    if (known.size === 0) return;
    let said = "";
    const split = (node: Text): ElementContent[] => {
      const out: ElementContent[] = [];
      let at = 0;
      const marker = SOURCE_REF;
      for (const match of node.value.matchAll(marker)) {
        const cited = citedNumbers(match);
        if (!cited.every((number) => known.has(number))) continue;
        const before = node.value.slice(at, match.index);
        said += before;
        if (before.trimEnd())
          out.push({ type: "text", value: before.trimEnd() });
        const claim = splitSentences(said.trimEnd()).at(-1) ?? "";
        for (const number of new Set(cited)) {
          out.push({
            type: "element",
            tagName: CITATION_REF_TAG,
            properties: {
              number: String(number),
              claim: claim.trim().slice(-400),
            },
            children: [{ type: "text", value: `[${number}]` }],
          });
        }
        at = match.index + match[0].length;
      }
      const rest = node.value.slice(at);
      said += rest;
      if (rest) out.push({ type: "text", value: rest });
      return out;
    };
    const walk = (node: Root | Element): void => {
      const next: Root["children"] = [];
      for (const child of node.children) {
        if (child.type === "text") {
          next.push(...split(child));
          continue;
        }
        if (child.type === "element") {
          if (BLOCKS.has(child.tagName)) said = "";
          if (
            SKIPPED.has(child.tagName) ||
            /\bkatex\b/.test(String(child.properties?.className ?? ""))
          ) {
            said += " ";
          } else walk(child);
        }
        next.push(child);
      }
      node.children = next as ElementContent[];
    };
    walk(tree);
  };
};

const citedReplies = new Map<string, readonly number[]>();
const MAX_CITED_REPLIES = 200;

export function rememberCitedReply(
  text: string,
  numbers: readonly number[],
): void {
  citedReplies.delete(text);
  citedReplies.set(text, numbers);
  if (citedReplies.size > MAX_CITED_REPLIES)
    citedReplies.delete(citedReplies.keys().next().value as string);
}

export function withoutCitationMarkers(
  text: string,
  numbers?: readonly number[],
): string {
  // Read aloud joins the parts of a reply, which are remembered one by one.
  const known =
    numbers ??
    [...citedReplies].flatMap(([reply, cited]) =>
      text.includes(reply.trim()) ? [...cited] : [],
    );
  return known.length
    ? withoutSourceMarks(
        text,
        known.map((number) => ({ number, text: "" })),
      )
    : text;
}

export function hasCitationMarker(
  text: string,
  numbers: ReadonlySet<number>,
): boolean {
  for (const match of text.matchAll(SOURCE_REF)) {
    if (citedNumbers(match).every((number) => numbers.has(number))) return true;
  }
  return false;
}

const COMMON = new Set(
  "a an and are as at be been but by can could did do does for from had has have how if in into is it its may more most must no not of on only or other our out over should so some such than that the their them then there these they this those through to under up use used was we were what when where which while who will with would you your document documents provided according based information passage source".split(
    " ",
  ),
);
const WORD = /[\p{L}\p{M}\p{N}]+(?:[.,:/-]\p{N}+)*/gu;
const HAS_NUMBER = /\p{N}/u;
const UNSPACED = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0e00-\u0eff]/;

function terms(text: string): string[] {
  const out: string[] = [];
  for (const [word] of text.normalize("NFKC").toLowerCase().matchAll(WORD)) {
    if (UNSPACED.test(word)) {
      for (let i = 0; i + 1 < word.length; i++) out.push(word.slice(i, i + 2));
    } else if (HAS_NUMBER.test(word)) out.push(word);
    else if (word.length > 2 && !COMMON.has(word))
      out.push(word.length > 5 ? word.replace(/(?:ing|ed|es|s)$/, "") : word);
  }
  return out;
}

type IndexedSentence = { sentence: string; found: ReadonlySet<string> };

const indexSentences = (passage: string): IndexedSentence[] =>
  splitSentences(passage).map((sentence) => ({
    sentence,
    found: new Set(terms(sentence)),
  }));

export const supportingSentence = (
  claim: string,
  passage: string,
): string | null =>
  bestSentence(new Set(terms(claim)), indexSentences(passage));

function bestSentence(
  wanted: ReadonlySet<string>,
  sentences: readonly IndexedSentence[],
): string | null {
  let best: string | null = null;
  let most = 1;
  for (const { sentence, found } of sentences) {
    let shared = 0;
    for (const term of wanted)
      if (found.has(term)) shared += HAS_NUMBER.test(term) ? 2 : 1;
    if (shared > most) [best, most] = [sentence.trim(), shared];
  }
  return best;
}

const UNBROKEN = new Set(["inlineCode", "link", "linkReference", "image"]);
const HIDDEN_IN_HTML = /<\/?[a-z][^<>]*$|<(a|code|pre|script|style)\b(?:(?!<\/\1)[^])*$/i;
const UNBROKEN_TAG = /^<(\/?)(a|code|pre)(?=[\s/>])/i;

function unbrokenHtml(nodes: readonly Nodes[]): [number, number][] {
  const opened = new Map<string, number[]>();
  const out: [number, number][] = [];
  for (const node of nodes) {
    const tag = node.type === "html" && UNBROKEN_TAG.exec(node.value);
    if (!tag) continue;
    const name = tag[2].toLowerCase();
    const at = node.position?.start.offset ?? 0;
    const stack = opened.get(name) ?? [];
    if (tag[1]) {
      const start = stack.pop();
      if (start !== undefined) out.push([start, at]);
    } else {
      stack.push(at);
      opened.set(name, stack);
    }
  }
  return out;
}

/** Where a number would change what is written: 1-based lines of code blocks, and offsets of inline spans. */
export function withoutSourceMarks(
  markdown: string,
  passages: readonly NumberedPassage[],
): string {
  if (!passages.length) return markdown;
  const known = new Set(passages.map(({ number }) => number));
  if (!hasCitationMarker(markdown, known)) return markdown;
  const escapes: TextEdit[] = [];
  const passes = [escapes];
  const shown = preprocessLaTeX(
    normalizeEscapedInlineMath(markdown, undefined, escapes),
    false,
    passes,
  );
  const found: [number, number][] = [];
  const literal: [number, number][] = [];
  const closing = new Map<number, number>();
  const opening = new Map<number, number>();
  const labelEnds = new Map<number, number>();
  const visit = (node: Nodes) => {
    const start = node.position?.start.offset ?? 0;
    const end = node.position?.end.offset ?? start;
    if (node.type === "html" && start < end) {
      if (/^<[a-z]/i.test(node.value)) opening.set(start, end);
      if (node.value.startsWith("</")) {
        labelEnds.set(end, start);
        closing.set(start, end);
      }
    }
    if (node.type === "link" || node.type === "linkReference") {
      const label = node.children.at(-1)?.position?.end.offset;
      if (label !== undefined && label < end) labelEnds.set(end, label);
    }
    if (UNBROKEN.has(node.type)) return;
    if ("children" in node) {
      literal.push(...unbrokenHtml(node.children));
      if (
        node.type === "strong" ||
        node.type === "emphasis" ||
        node.type === "delete"
      ) {
        const inner = node.children.at(-1)?.position?.end.offset;
        if (inner !== undefined && inner < end) closing.set(inner, end);
      }
      node.children.forEach(visit);
    }
    if ((node.type !== "text" && node.type !== "html") || !node.position) return;
    const text = shown.slice(start, end);
    if (node.type === "html")
      for (const { 0: tag, index } of text.matchAll(/<\/?[a-z][^<>]*>/gi)) {
        const [from, to] = [start + index, start + index + tag.length];
        if (tag.startsWith("</")) {
          labelEnds.set(to, from);
          closing.set(from, to);
        }
        else opening.set(from, to);
      }
    const spans: [number, number][] = [];
    let last: [number, number] | undefined;
    for (const match of text.matchAll(SOURCE_REF)) {
      if (!known.has(Number(match[1]))) continue;
      if (node.type === "html" && HIDDEN_IN_HTML.test(text.slice(0, match.index))) continue;
      const from = start + match.index;
      if (literal.some(([open, close]) => open < from && from < close))
        continue;
      const to = from + match[0].length;
      if (last && /^[ \t,;،、，]*$/.test(shown.slice(last[1], from))) last[1] = to;
      else spans.push((last = [from, to]));
    }
    for (const [from, to] of spans)
      found.push(shown[from - 1] === "(" && shown[to] === ")" ? [from - 1, to + 1] : [from, to]);
  };
  visit(
    fromMarkdown(shown, {
      extensions: [gfm(), math({ singleDollarTextMath: true })],
      mdastExtensions: [
        // The transforms split text at an email address and lose its position.
        gfmFromMarkdown().map((syntax) => ({ ...syntax, transforms: [] })),
        mathFromMarkdown(),
      ],
    }),
  );
  const spans = passes.reduceRight<[number, number][]>(
    (later, edits) => spansBeforeEdits(later, edits),
    found,
  );
  let kept = "";
  let at = 0;
  for (const [index, [from, to]] of spans.entries()) {
    const marks = markdown.slice(from, to);
    if (marks !== shown.slice(...found[index])) continue;
    const line = markdown.lastIndexOf("\n", from - 1) + 1;
    const before = markdown.slice(line, from);
    const after = markdown.slice(to);
    {
      const end = found[index][1];
      let boundary = end;
      while (closing.has(boundary)) boundary = closing.get(boundary)!;
      const close = after.slice(0, boundary - end);
      let right = boundary;
      while (opening.has(right)) right = opening.get(right)!;
      const next = /^(?:[*_~`]*!?\[)?[*_~`]*\\?([\p{Sc}\p{L}\p{N}])/u.exec(
        shown.slice(right),
      )?.[1];
      const trim = close || !next;
      kept +=
        markdown.slice(at, trim ? line + before.trimEnd().length : from) +
        close;
      if (next) {
        const prefix = (close ? before.trimEnd() : before).replace(
          /[*_~`]+$/,
          "",
        );
        let leftEdge = found[index][0] - (before.length - prefix.length);
        while (labelEnds.has(leftEdge)) leftEdge = labelEnds.get(leftEdge)!;
        const prev = /([\p{Sc}\p{L}\p{M}\p{N}])[*_~`]*$/u.exec(
          shown.slice(0, leftEdge),
        )?.[1];
        if (prev && !UNSPACED.test(prev + next)) kept += " ";
      }
      at = to + close.length;
    }
  }
  return kept + markdown.slice(at);
}
