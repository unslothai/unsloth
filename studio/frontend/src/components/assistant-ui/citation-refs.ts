// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { Element, ElementContent, Root, Text } from "hast";
import type { Nodes } from "mdast";
import { fromMarkdown } from "mdast-util-from-markdown";
import type { Plugin } from "unified";

export const CITATION_REF_TAG = "citation-ref";

export interface NumberedPassage {
  number: number;
  text: string;
}

const NUMBER_LIST = String.raw`\d{1,4}(?:\s*[,;]\s*\d{1,4})*`;
// [3], [1, 2], 【3】, and what small models write from the passage markup: [chunk 3], [id="3"], (chunk id: 3).
const MARKER = new RegExp(
  String.raw`(?:\[|【)(?:chunk\s*)?(?:id\s*[:=]?\s*)?["']?(${NUMBER_LIST})["']?(?:\]|】)|\(chunk\s+(?:id\s*[:=]?\s*)?["']?(${NUMBER_LIST})["']?\)`,
  "gi",
);

const SENTENCE_END = /[.!?。！？।؟]["'”’)\]]*(?=\s|$)|[。！？]|\n/g;

function lastSentence(text: string): string {
  const trimmed = text.trimEnd();
  let start = 0;
  for (const match of trimmed.matchAll(SENTENCE_END)) {
    const end = match.index + match[0].length;
    if (end < trimmed.length) start = end;
  }
  return trimmed.slice(start).trim().slice(-400);
}

const SKIPPED = new Set([
  "a",
  "code",
  "pre",
  "math",
  "svg",
  "script",
  "style",
  CITATION_REF_TAG,
]);
const BLOCKS = new Set([
  "p",
  "li",
  "td",
  "th",
  "h1",
  "h2",
  "h3",
  "h4",
  "h5",
  "h6",
  "blockquote",
  "dd",
  "dt",
]);

export const rehypeCitationRefs: Plugin<[{ numbers: number[] }], Root> =
  function rehypeCitationRefs({ numbers }) {
    const known = new Set(numbers);
    return (tree) => {
      if (known.size === 0) return;
      let said = "";
      const split = (node: Text): ElementContent[] => {
        const out: ElementContent[] = [];
        let at = 0;
        for (const match of node.value.matchAll(MARKER)) {
          const cited = (match[1] ?? match[2] ?? "").split(/[,;]/).map(Number);
          if (!cited.every((number) => known.has(number))) continue;
          const before = node.value.slice(at, match.index);
          said += before;
          if (before.trimEnd())
            out.push({ type: "text", value: before.trimEnd() });
          for (const number of new Set(cited)) {
            out.push({
              type: "element",
              tagName: CITATION_REF_TAG,
              properties: { number: String(number), claim: lastSentence(said) },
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
  const known = new Set(
    numbers ??
      [...citedReplies].flatMap(([reply, cited]) =>
        text.includes(reply.trim()) ? [...cited] : [],
      ),
  );
  if (known.size === 0) return text;
  return text.replace(
    new RegExp(String.raw`[ \t]*(?:${MARKER.source})`, "gi"),
    (marker, square, round) =>
      String(square ?? round)
        .split(/[,;]/)
        .every((number) => known.has(Number(number)))
        ? ""
        : marker,
  );
}

export function hasCitationMarker(
  text: string,
  numbers: ReadonlySet<number>,
): boolean {
  for (const match of text.matchAll(MARKER)) {
    if (
      (match[1] ?? match[2] ?? "")
        .split(/[,;]/)
        .every((number) => numbers.has(Number(number)))
    )
      return true;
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

export function splitSentences(text: string): string[] {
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

type IndexedSentence = { sentence: string; found: ReadonlySet<string> };

function indexSentences(passage: string): IndexedSentence[] {
  return splitSentences(passage).map((sentence) => ({
    sentence,
    found: new Set(terms(sentence)),
  }));
}

export function supportingSentence(
  claim: string,
  passage: string,
): string | null {
  return bestSentence(new Set(terms(claim)), indexSentences(passage));
}

function bestSentence(
  wanted: ReadonlySet<string>,
  sentences: readonly IndexedSentence[],
): string | null {
  let best: { sentence: string; shared: number } | null = null;
  for (const { sentence, found } of sentences) {
    let shared = 0;
    for (const term of wanted)
      if (found.has(term)) shared += HAS_NUMBER.test(term) ? 2 : 1;
    if (shared > (best?.shared ?? 1))
      best = { sentence: sentence.trim(), shared };
  }
  return best?.sentence ?? null;
}

const NEGATION =
  /(?<!\p{L})(?:not?|never|none|cannot|without|nicht|kein\p{L}*|ohne|pas|jamais|sans|nunca|sin|não|sem|non|senza|не|нет|без)(?!\p{L})|n['’]t(?!\p{L})|[不没沒未無]|ない|ません|않|없|ไม่/iu;

type IndexedPassage = {
  number: number;
  terms: ReadonlySet<string>;
  sentences: () => IndexedSentence[];
};

function indexPassage({ number, text }: NumberedPassage): IndexedPassage {
  let sentences: IndexedSentence[] | undefined;
  return {
    number,
    terms: new Set(terms(text)),
    sentences: () => (sentences ??= indexSentences(text)),
  };
}

/** Shared words alone would let "is not covered" or "99 months" cite a passage that says otherwise. */
function contradicts(
  sentence: string,
  wanted: readonly string[],
  passage: IndexedPassage,
): boolean {
  if (wanted.some((term) => HAS_NUMBER.test(term) && !passage.terms.has(term)))
    return true;
  const support = bestSentence(new Set(wanted), passage.sentences()) ?? "";
  return NEGATION.test(sentence) !== NEGATION.test(support);
}

const MIN_TERMS = 3;
const MIN_SHARE = 0.7;

function passageMatcher(
  passages: readonly NumberedPassage[],
): (sentence: string) => number | null {
  const indexed = passages.map(indexPassage);
  const weight = (term: string) => {
    const holders = indexed.filter((passage) => passage.terms.has(term)).length;
    return (
      Math.log(1 + (indexed.length + 1) / (holders + 0.5)) *
      (HAS_NUMBER.test(term) ? 2 : 1)
    );
  };
  return (sentence) => {
    const wanted = [...new Set(terms(sentence))];
    if (wanted.length < MIN_TERMS) return null;
    const weights = wanted.map(weight);
    const total = weights.reduce((sum, w) => sum + w, 0);
    const shares = indexed
      .map((passage) => ({
        passage,
        share:
          wanted.reduce(
            (sum, term, i) => sum + (passage.terms.has(term) ? weights[i]! : 0),
            0,
          ) / total,
      }))
      .sort((a, b) => b.share - a.share);
    const [first, second] = shares;
    if (!first || first.share < MIN_SHARE) return null;
    const { passage } =
      second?.share === first.share &&
      second.passage.number < first.passage.number
        ? second
        : first;
    return contradicts(sentence, wanted, passage) ? null : passage.number;
  };
}

const PLAIN_LINE =
  /^(?!\s*(?:#{1,6}\s|```|~~~|\||>|<|\$\$|!\[|-{3,}\s*$|\*{3,}\s*$|\[[^\]]+\]:)).*[\p{L}\p{N}]/u;

const UNBROKEN = new Set(["inlineCode", "link", "linkReference", "image"]);

/** Where a number would change what is written: 1-based lines of code blocks, and offsets of inline spans. */
function untouchable(markdown: string) {
  const codeLines = new Set<number>();
  const spans: { start: number; end: number }[] = [];
  const visit = (node: Nodes) => {
    if (node.position) {
      const { start, end } = node.position;
      if (node.type === "code")
        for (let line = start.line; line <= end.line; line++)
          codeLines.add(line);
      else if (UNBROKEN.has(node.type))
        spans.push({ start: start.offset ?? 0, end: end.offset ?? 0 });
    }
    if ("children" in node) node.children.forEach(visit);
  };
  visit(fromMarkdown(markdown));
  return { codeLines, spans };
}

export function addMissingCitations(
  markdown: string,
  passages: readonly NumberedPassage[],
): string {
  if (passages.length === 0) return markdown;
  const match = passageMatcher(passages);
  const { codeLines, spans } = untouchable(markdown);
  let lineStart = 0;
  return markdown
    .split("\n")
    .map((line, index) => {
      let at = lineStart;
      lineStart += line.length + 1;
      if (codeLines.has(index + 1) || !PLAIN_LINE.test(line)) return line;
      const sentences: string[] = [];
      let open = "";
      for (const piece of splitSentences(line)) {
        const end = at + piece.trimEnd().length;
        at += piece.length;
        open += piece;
        if (spans.some((span) => span.start < end && end < span.end)) continue;
        sentences.push(open);
        open = "";
      }
      if (open) sentences.push(open);
      const cited = sentences.map(match);
      return sentences
        .map((sentence, i) => {
          const number = cited[i];
          if (number == null || cited[i + 1] === number) return sentence;
          const body = sentence.trimEnd();
          return `${body} [${number}]${sentence.slice(body.length)}`;
        })
        .join("");
    })
    .join("\n");
}
