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
import { attachmentFileKind } from "../../features/chat/lib/attachment-file-kind.ts";
import { normalizeEscapedInlineMath } from "../../lib/escaped-inline-math.ts";
import { preprocessLaTeX } from "../../lib/latex.ts";
import { type TextEdit, spansBeforeEdits } from "../../lib/text-edits.ts";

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
const BLOCKS = new Set("p li td th h1 h2 h3 h4 h5 h6 blockquote dd dt".split(" "));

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
              properties: { number: String(number), claim: claim.trim().slice(-400) },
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
    (...match) =>
      citedNumbers(match).every((number) => known.has(number)) ? "" : match[0],
  );
}

export function hasCitationMarker(
  text: string,
  numbers: ReadonlySet<number>,
): boolean {
  for (const match of text.matchAll(MARKER)) {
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

type IndexedSentence = {
  sentence: string;
  found: ReadonlySet<string>;
  fact?: ReturnType<typeof fact>;
};

// Unlike search terms, keep bounds, signs and units when comparing claims.
function phrasing(text: string) {
  return text.normalize("NFC").trim().replace(/\s+/g, " ")
    .replace(/^The /, "").replace(/(?: details)?\. (?:It|This) /, " ").replace(/\.$/, "");
}

const QUANTITY = /\p{N}+(?:[.,]\p{N}+)*/u;

function fact(phrase: string) {
  phrase = phrase.normalize("NFKC");
  const amount = (phrase.match(QUANTITY)?.[0] ?? "").replace(/^0+(?=\d)/, "");
  const decimal = amount.replace(/[.,](?=\d{3}[.,])/g, "").replace(",", ".");
  const value = decimal.replace(/(\.\d*[1-9])0+$|\.0+$/, "$1");
  return {
    pattern: phrase.replace(/\bcurrently\b\s*/gi, "").replace(/\bper (week|month|year)\b/g, "$1ly")
      .replace(QUANTITY, "#"),
    // A final group of three digits can be either decimals or thousands.
    values: /\.\d{3}$/.test(decimal) ? [value, decimal.replace(".", "")] : [value],
  };
}

const indexSentences = (passage: string): IndexedSentence[] =>
  splitSentences(passage).map((sentence) => ({
    sentence: sentence.trim(),
    found: new Set(terms(sentence)),
  }));

export const supportingSentence = (
  claim: string,
  passage: string,
): string | null =>
  bestSentence(new Set(terms(claim)), indexSentences(passage))?.sentence ?? null;

function bestSentence(
  wanted: Iterable<string>,
  sentences: readonly IndexedSentence[],
) {
  let best: IndexedSentence | undefined;
  let most = 1;
  for (const entry of sentences) {
    const { found } = entry;
    let shared = 0;
    for (const term of wanted)
      if (found.has(term)) shared += HAS_NUMBER.test(term) ? 2 : 1;
    if (shared > most) {
      best = entry;
      most = shared;
    }
  }
  return best;
}

const NEGATION =
  /(?<!\p{L})(?:not?|never|none|cannot|without|nicht|kein\p{L}*|ohne|pas|jamais|sans|nunca|sin|não|sem|non|senza|не|нет|без)(?!\p{L})|n['’]t(?!\p{L})|[不没沒未無]|ない|ません|않|없|ไม่/iu;

type IndexedPassage = {
  number: number;
  terms: ReadonlySet<string>;
  text: string;
  phrase?: string;
  sentences: () => IndexedSentence[];
};

function indexPassage({ number, text }: NumberedPassage): IndexedPassage {
  let sentences: IndexedSentence[] | undefined;
  return {
    number,
    text,
    terms: new Set(terms(text)),
    sentences: () => (sentences ??= indexSentences(text)),
  };
}

const MIN_TERMS = 3;
const MIN_SHARE = 0.7;
const BOUND = /[<>≤≥]|\b(?:than|at least|at most|under|over|up to|minimum|maximum)\b/iu;
const PREDICATE = /\s+(?:costs?|charges?|includes?|is|are|has|have|offers?)\s+/iu;
const PRICE_ROW = /^\p{L}+\s+(?:costs?|charges?)\s+\p{Sc}\p{N}+(?:[.,]\p{N}+)*(?: per (?:week|month|year))?\.?$/iu;
type Support = "denied" | "conflict" | "neutral" | "direct" | "exact";

function numericSupport(
  passage: IndexedPassage,
  wanted: readonly string[],
  claim: { single: string; phrase: string; fact: ReturnType<typeof fact> },
): Support {
  const { single, phrase } = claim;
  const sentences = passage.sentences();
  const match = bestSentence(wanted, sentences);
  if (!match || NEGATION.test(match.sentence)) return "denied";
  const currency = /\p{Sc}/u.test(phrase);
  if (!currency && (match.found.has(single) || !HAS_NUMBER.test(match.sentence))) return "neutral";
  if (currency && (passage.phrase ??= phrasing(passage.text)) === phrase) return "exact";

  const evidence = currency ? sentences : [match];
  const readFact = (entry: IndexedSentence) => entry.fact ??= fact(phrasing(entry.sentence));
  const sameValue = (source: ReturnType<typeof fact>) =>
    source.values.some((v) => claim.fact.values.includes(v));
  const conflict = evidence.some((other) => {
    if (other.found.has(single) || !HAS_NUMBER.test(other.sentence)) return false;
    const source = readFact(other);
    return source.pattern === claim.fact.pattern && !sameValue(source);
  });
  if (!conflict && (!currency || match !== sentences[0] || phrasing(match.sentence) !== phrase))
    return "neutral";
  const subject = claim.fact.pattern.split(PREDICATE, 1)[0]!;
  const names = terms(subject);
  const differentSubject = (entry: IndexedSentence) => {
    const [prefix, predicate] = entry.sentence.split(PREDICATE, 2);
    if (!predicate || /^(?:it|this|they|these)\b/i.test(prefix!)) return false;
    const other = terms(prefix!);
    return names.some((term) => !entry.found.has(term)) &&
      other.some((term) => !names.includes(term));
  };
  if (!conflict) {
    return sentences.slice(1).every((entry) =>
      differentSubject(entry) && PRICE_ROW.test(entry.sentence)
    ) ? "direct" : "neutral";
  }

  if (/^\p{L}/u.test(single)) {
    // Reject only if all descriptive evidence belongs to the other model.
    const shared = sentences.some((entry) => entry !== match &&
      wanted.some((term) => term !== single && entry.found.has(term)));
    return shared ? "neutral" : "conflict";
  }

  if (subject.includes("#")) return "neutral";
  for (const entry of sentences) {
    if (!entry.found.has(single) && (!HAS_NUMBER.test(entry.sentence) || !sameValue(readFact(entry)))) continue;
    if (!differentSubject(entry)) return "neutral";
  }
  return "conflict";
}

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
    let best: IndexedPassage | undefined;
    let most = MIN_SHARE;
    const numbers = wanted.filter((term) => HAS_NUMBER.test(term));
    const negative = NEGATION.test(sentence);
    const single = numbers.length === 1 && !negative && !BOUND.test(sentence)
      ? numbers[0] : undefined;
    const phrase = single ? phrasing(sentence) : "";
    const claim = single ? { single, phrase, fact: fact(phrase) } : null;
    let support: Support = "neutral";
    let fallback: number | undefined;
    for (const passage of indexed) {
      let held = 0;
      for (let i = 0; i < wanted.length; i++)
        if (passage.terms.has(wanted[i]!)) held += weights[i]!;
      const share = held / total;
      if (share < most) continue;
      // A fallback needs direct support, not just the absence of a contradiction.
      if (claim && share === 1) {
        const score = numericSupport(passage, wanted, claim);
        if (score === "direct" && (fallback === undefined || passage.number < fallback))
          fallback = passage.number;
        if (share === most && best) {
          const exact = score === "exact";
          if (exact !== (support === "exact") ? !exact : best.number < passage.number) continue;
        }
        support = score;
      } else if (share === most && best && best.number < passage.number) {
        continue;
      }
      best = passage;
      most = share;
    }
    if (!best) return null;
    if (numbers.some((term) => !best.terms.has(term))) return null;
    if (claim) {
      if (most < 1) support = numericSupport(best, wanted, claim);
      if (support === "denied") return null;
      return support === "conflict" ? fallback ?? null : best.number;
    }
    const highlight = bestSentence(wanted, best.sentences())?.sentence ?? "";
    return negative === NEGATION.test(highlight) ? best.number : null;
  };
}

const PLAIN_LINE =
  /^(?!\s*(?:#{1,6}\s|```|~~~|\||>|<|\$\$|!\[|-{3,}\s*$|\*{3,}\s*$|\[[^\]]+\]:)).*[\p{L}\p{N}]/u;

const UNBROKEN = new Set(["inlineCode", "link", "linkReference", "image"]);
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

const BETWEEN = String.raw`[ \t,;،、，]*`;
const LEADING_GAP = new RegExp("^" + BETWEEN);
const FILE_REF = new RegExp(
  String.raw`\b([a-zA-Z_]\w*)((?:\[["']?\d+(?:[ \t]*,[ \t]*\d+)*["']?\])+)|` + MARKER.source,
  "gi",
);
const MARKS = `(?:${MARKER.source})(?:${BETWEEN}(?:${MARKER.source}))*`;
const MARKS_IN_TEXT = new RegExp(String.raw`\(${MARKS}\)|${MARKS}`, "gi");
const MARK_AND_GAP = new RegExp(`(?:${MARKER.source})${BETWEEN}`, "gi");
const LAST_GAP = new RegExp(String.raw`${BETWEEN}(?=\)?$)`);

function unknownMarks(marks: string, known: ReadonlySet<number>): string {
  const left = marks
    .replace(MARK_AND_GAP, (...match) =>
      citedNumbers(match).every((number) => known.has(number)) ? "" : match[0],
    )
    .replace(LAST_GAP, "");
  return left === "()" ? "" : left;
}

function literalRefs(mark: string): string[] {
  return /^\[\d[\d\s,;]*\]$/.test(mark)
    ? mark.slice(1, -1).split(/[,;]/).map((n) => `[${Number(n)}]`)
    : [mark];
}

function belongsToText(
  before: string,
  after: string,
  marks: string,
  inFiles: ReadonlySet<string>,
  mixed: boolean,
): boolean {
  if (/(?:^|\||<br\s*\/?>)(?:[\s>*_+#-]|\d+[.)]\s)*$|\\$/i.test(before))
    return true;
  if (/[*_~]$/.test(before) && /^[*_~]/.test(after)) return true;
  const subscript = /^\(?\[["']?\d+["']?(?:[ \t]*,|\])/.test(marks);
  if (subscript) {
    if (/,[ \t]*$/.test(before) && /^[ \t]*\]/.test(after)) return true;
    if (/(?:=|\breturn|\byield|["']:|\[)[ \t(]*$/.test(before)) return true;
    if (marks.startsWith("(") && /[\w)]$/.test(before)) return true;
    if (/[\w)\]]\((?:[^()]*,)?[ \t]*[\w.]*$/.test(before)) return true;
    if (
      /[\p{L}\p{N}_-]$/u.test(before) &&
      /^[ \t]*(?:[!?:+\-*/%&|^<>@]{0,3}=|[+\-*/%&|^<>@]{1,3}[ \t]*[\w('"\[+-])/.test(after)
    )
      return true;
    if (/[\w)\]][ \t]*[!+\-*/%&|^<>=@]{1,4}[ \t]*\w+$/.test(before)) return true;
    const ext = /^\.[a-z0-9]+/i.exec(after)?.[0];
    if (
      ext &&
      (/^\.(?:[a-z0-9]|[A-Z]{2})/.test(ext) ||
        attachmentFileKind("file" + ext, undefined) !== "file")
    )
      return true;
  }
  const attached = subscript && /[\p{Script=Latin}\p{M}_]$/u.test(before);
  if (mixed && attached) return true;
  if (
    !/^[ \t]*[*_]*[\p{L}\p{N}]/u.test(after) ||
    /[.!?…:;][*_"'”’)]*\s*$/.test(before)
  )
    return false;
  if (attached || !inFiles.size) return attached;
  for (const [mark] of marks.matchAll(MARKER))
    if (literalRefs(mark).some((ref) => inFiles.has(ref))) return true;
  return false;
}

export function withoutSourceMarks(
  markdown: string,
  passages: readonly NumberedPassage[],
): string {
  if (!passages.length) return markdown;
  const known = new Set(passages.map(({ number }) => number));
  if (!hasCitationMarker(markdown, known)) return markdown;
  const inFiles = new Set<string>();
  const indices = new Map<string, Set<string>>();
  for (const { text } of passages) {
    for (const [token, name, suffix] of text.matchAll(FILE_REF)) {
      if (!name) {
        for (const ref of literalRefs(token)) inFiles.add(ref);
      } else {
        const seen = indices.get(name) ?? new Set<string>();
        seen.add(suffix);
        indices.set(name, seen);
      }
    }
  }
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
      if (node.type === "strong" || node.type === "emphasis" || node.type === "delete") {
        const inner = node.children.at(-1)?.position?.end.offset;
        if (inner !== undefined && inner < end) closing.set(inner, end);
      }
      node.children.forEach(visit);
    }
    if (node.type !== "text" || !node.position) return;
    const text = shown.slice(start, end);
    const unfinishedCode = text.search(/(?<!\\)`/);
    for (const { 0: marks, index } of text.matchAll(MARKS_IN_TEXT)) {
      if (unfinishedCode >= 0 && index > unfinishedCode) break;
      let from = start + index;
      const to = from + marks.length;
      if (literal.some(([open, close]) => open < from && from < close)) continue;
      if (indices.size && marks.startsWith("[")) {
        const name = /\b[a-zA-Z_]\w*$/.exec(text.slice(0, index))?.[0];
        let prefix = 0;
        for (const suffix of indices.get(name ?? "") ?? []) {
          if (marks.startsWith(suffix)) prefix = Math.max(prefix, suffix.length);
        }
        if (prefix) {
          from += prefix;
          if (from < to) from += marks.slice(prefix).match(LEADING_GAP)![0].length;
        }
      }
      if (from < to) found.push([from, to]);
    }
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
    const left = unknownMarks(marks, known);
    if (left !== marks && !belongsToText(before, after, marks, inFiles, !!left)) {
      const end = found[index][1];
      let boundary = end;
      while (closing.has(boundary)) boundary = closing.get(boundary)!;
      const close = after.slice(0, boundary - end);
      let right = boundary;
      while (opening.has(right)) right = opening.get(right)!;
      const next = /^(?:[*_~`]*!?\[)?[*_~`]*\\?([\p{Sc}\p{L}\p{N}])/u.exec(shown.slice(right))?.[1];
      const trim = !left && (close || !next);
      kept += markdown.slice(at, trim ? line + before.trimEnd().length : from) + left + close;
      if (!left && next) {
        const prefix = (close ? before.trimEnd() : before).replace(/[*_~`]+$/, "");
        let leftEdge = found[index][0] - (before.length - prefix.length);
        while (labelEnds.has(leftEdge)) leftEdge = labelEnds.get(leftEdge)!;
        const prev = /([\p{Sc}\p{L}\p{M}\p{N}])[*_~`]*$/u.exec(shown.slice(0, leftEdge))?.[1];
        if (prev && !UNSPACED.test(prev + next)) kept += " ";
      }
      at = to + close.length;
    }
  }
  return kept + markdown.slice(at);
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
