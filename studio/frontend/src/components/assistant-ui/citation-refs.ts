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
  amounts: () => Amounts;
};

const indexSentences = (passage: string): IndexedSentence[] =>
  splitSentences(passage).map((sentence) => {
    const found = new Set(terms(sentence));
    let amounts: Amounts | undefined;
    return { sentence, found, amounts: () => (amounts ??= indexAmounts(sentence, found)) };
  });

export const supportingSentence = (
  claim: string,
  passage: string,
): string | null => bestSentence(new Set(terms(claim)), indexSentences(passage));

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
const QUANTITY = /^\p{N}/u;
const REFERS_BACK = /(?<!\p{L})(?:its?|s?he|his|hers?|this|they|these|their|same|former|latter)(?!\p{L})/iu;
/** "Each plan" and "renewal" name no rival of "Basic plan". */
const NO_NAME = new Set(
  terms("each every all any both either above said aforementioned renewal renewing later subsequent following additional extra ongoing continued billing"),
);
// REFERS_BACK and COMMON are English; elsewhere "elle" would read as a name.
const ENGLISH = /\b(?:the|and|are|has|have|with|from|costs?|(?:month|year|day|hour)(?:s|ly)?)\b/i;
/** "$25" supports "less than $45" and "used to cost $45". */
const BOUND =
  /\b(?:than|under|below|over|above|beyond|up to|at (?:least|most)|within|exceed(?:s|ed|ing)?|used to|or (?:so|up|\p{L}+er)|more|less|min(?:imum)?|max(?:imum)?|start(?:s|ing)?|as \p{L}+ as|from \p{Sc}?\p{N}+|capped|close to|can|could|might|about|around|circa|approx(?:imately)?|roughly|nearly|almost)\b/iu;
const INEXACT = /\p{Sm}|\?|[-–(]\s*\p{Sc}?\s*\p{N}|\p{Sc}\s?[\p{N}.,]+\s?[kmb]n?\b/iu;
const COST = /\b(?:cost|price)s?\b/i;
/** Any other word can change an amount: "$45 more", "if", "will", "Cost Plus". */
const HARMLESS = new Set("A An The a an the is are of at cost costs price prices".split(" "));
const AMOUNT = /(\p{Sc})?\s?\p{N}[\p{N}.,]*\s?(%|\p{Sc}(?!\s?\p{N})|\p{L}+)?/gu;

/** "45 API calls" does not give a price of $45, nor the other way round. */
const SIGN = /\p{Sc}/u;
const NAMED =
  "(?:usd|eur|gbp|jpy|cny|inr|krw|cad|aud|nzd|sgd|hkd|chf|sek|nok|dkk|pln|brl|mxn|dollars?|euros?|yen|yuan|rupees?|francs?|pesos?)";
const CURRENCY = new RegExp(
  String.raw`\p{Sc}\s?\p{N}|\p{N}\s?(?:\p{Sc}|(?:\p{L}+\s)?${NAMED}\b)|\b${NAMED}\s?\p{N}`,
  "iu",
);
const MONEY = /\p{Sc}|\b(?:pound|pric|cost|fee|rate|pa(?:y|id)|charge|bill|earn)/iu;

/** $540 per year does not contradict $45 per month. */
const PERIODS = [/\b(?:year|annual)/i, /\bmonth/i, /\bweek/i, /\bda(?:y|ily)/i, /\bhour/i, /\bminute/i, /\bper.second/i, /\bquarter/i];
function otherPeriod(claim: string, sentence: string): boolean {
  const [ours, theirs] = [claim, sentence].map((text) => PERIODS.filter((period) => period.test(text)));
  return ours!.length > 0 && theirs!.length > 0 && !ours!.some((period) => theirs!.includes(period));
}

const singular = (term: string): string => term.replace(/s$/, "");

const WRITTEN_UNITS: [RegExp, string][] = [
  [/^(?:usd|dollars?)$/i, "$"],
  [/^(?:eur|euros?)$/i, "€"],
  [/^gbp$/i, "£"],
  [/^percent$/i, "%"],
];

/** "$", "%" or "hour" for each amount: 100 API calls say nothing about a price. */
const units = (text: string): string[] =>
  [...text.matchAll(AMOUNT)].map(
    ([, sign, unit = ""]) =>
      sign ?? WRITTEN_UNITS.find(([name]) => name.test(unit))?.[1] ?? terms(unit)[0] ?? unit,
  );

/** 45.50 is 45.5, 1,200 is 1200, and 100Mbps is 100. */
function plainNumber(term: string): number | string {
  const digits = term.replace(/(?<=\p{N})\p{L}+$/u, "");
  const value = Number(digits.replace(/,(?=\d{3}(?!\d))/g, "").replace(",", "."));
  return Number.isNaN(value) ? term : value;
}

/** Runs of words with no small word or comma between them: "On renewal | the | Basic plan costs". */
function phrases(text: string): string[][] {
  const out: string[][] = [[]];
  for (const [word] of text.matchAll(/[\p{L}\p{M}]+|[,;:]/gu)) {
    const found = COMMON.has(word) ? [] : terms(word);
    if (found.length) out.at(-1)!.push(...found);
    else out.push([]);
  }
  return out.filter((phrase) => phrase.length);
}

/** The words as written, with "#" for the amount. */
const wording = (text: string): string =>
  text
    .normalize("NFKC")
    .replace(/\p{N}+(?:[.,]\p{N}+)*/gu, "#")
    .split(/\s+/)
    .map((word) => word.replace(/[.,;:!…]+$/, "").replace(/['’]s$/, ""))
    .filter((word) => word && !HARMLESS.has(word))
    .join(" ");

type Amounts = {
  wording: () => string;
  units: readonly string[];
  subject: readonly string[];
  /** The words before the amount, or undefined when the sentence does not give it. */
  before: (amount: number | string) => string[][] | undefined;
};

function indexAmounts(sentence: string, found: ReadonlySet<string>): Amounts {
  const plain = sentence.normalize("NFKC").toLowerCase();
  const written = new Map<number | string, string>();
  for (const term of found)
    if (HAS_NUMBER.test(term) && !written.has(plainNumber(term))) written.set(plainNumber(term), term);
  const seen = new Map<string, string[][]>();
  let words: string | undefined;
  return {
    wording: () => (words ??= wording(sentence)),
    units: units(sentence),
    subject: subject(sentence),
    before: (amount) => {
      const term = written.get(amount);
      if (term === undefined) return undefined;
      const before = seen.get(term) ?? phrases(plain.slice(0, plain.indexOf(term)));
      seen.set(term, before);
      return before;
    },
  };
}

/** "Basic plan" in "The cost of the Basic plan is $45" and in "The Basic plan has a cost of $45". */
function subject(text: string): string[] {
  let found: string[] = [];
  let earlier: string[] = [];
  for (const [word] of text.toLowerCase().matchAll(/[\p{L}\p{M}]+|[,;:\p{N}]/gu)) {
    const amount = HAS_NUMBER.test(word);
    const said = amount || COMMON.has(word) ? [] : terms(word);
    if (said.length) found.push(...said);
    else if (word === "of" || (word === "for" && !earlier.length)) [earlier, found] = [found, []];
    else if (found.length || (amount && earlier.length)) break;
  }
  return found.length ? found : earlier;
}

/** Whether a sentence gives the amount of the claim, and not to something else. */
function givesTo(claim: string, wanted: readonly string[]): (sentence: IndexedSentence) => boolean {
  const amount = plainNumber(wanted.find((term) => HAS_NUMBER.test(term))!);
  const price = CURRENCY.test(claim);
  const name = subject(claim);
  const owner = name.map(singular);
  const known = new Set([...NO_NAME, ...wanted.map(singular)]);
  return ({ sentence, found, amounts }) => {
    const before = amounts().before(amount);
    if (!before) return false;
    if (price ? !MONEY.test(sentence) && !CURRENCY.test(sentence) : amounts().units.every((unit) => SIGN.test(unit))) return false;
    if (found.has(name[0]!) || REFERS_BACK.test(sentence)) return true;
    if (owner.includes(singular(amounts().subject[0] ?? ""))) return true;
    // "Family plan" stands where the claim has "Basic plan".
    return !before.some((phrase) =>
      phrase
        .slice(0, Math.max(0, phrase.findIndex((term) => owner.includes(singular(term)))))
        .some((term) => !known.has(singular(term))),
    );
  };
}

/** "Basic costs $25. Family costs $45." does not say that Basic costs $45. */
function givesAnotherNumber(
  claim: string,
  wanted: readonly string[],
  passage: IndexedPassage,
): boolean {
  const numbers = wanted.filter((term) => HAS_NUMBER.test(term));
  const [number] = numbers;
  if (numbers.length !== 1 || !QUANTITY.test(number!) || !passage.terms.has(number!))
    return false;
  if (!ENGLISH.test(claim) || [BOUND, INEXACT, NEGATION].some((other) => other.test(claim))) return false;
  const [unit, another] = units(claim);
  // Pounds are money or weight.
  if (another !== undefined || unit === "pound") return false;
  // A year places a claim in time, as a heading does.
  if (/^(?:19|20)\d\d$/.test(number!) && !SIGN.test(unit!)) return false;
  const words = wanted.filter((term) => term !== number);
  const sentences = passage.sentences();
  const amount = plainNumber(number!);
  const other = sentences.find(
    ({ sentence, found, amounts }) =>
      words.filter((term) => found.has(term)).length * 2 >= words.length &&
      amounts().units.includes(unit!) &&
      !amounts().before(amount) &&
      ENGLISH.test(sentence) &&
      !otherPeriod(claim, sentence),
  );
  const lead = wanted.slice(0, wanted.indexOf(number!));
  if (!other || !lead.some((term) => other.found.has(term))) return false;
  return !sentences.some(givesTo(claim, wanted));
}

/** A passage takes the place of a rejected one only for a price, and a sentence with the words of the claim in the same
 *  order: "Family", "per year", "additional" or a second amount could each change what the amount is for. */
function canReplace(claim: string, wanted: readonly string[], passage: IndexedPassage): boolean {
  const amount = plainNumber(wanted.find((term) => HAS_NUMBER.test(term))!);
  const [unit] = units(claim);
  if (!SIGN.test(unit!)) return false;
  const ours = wording(claim);
  return passage.sentences().some(({ sentence, amounts }) => {
    if (sentence.length > 2 * claim.length) return false;
    const given = amounts();
    return (
      given.units.length === 1 &&
      given.units[0] === unit &&
      given.before(amount) !== undefined &&
      COST.test(sentence) === COST.test(claim) &&
      given.wording() === ours
    );
  });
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
    const share = (passage: IndexedPassage) =>
      weights.reduce((sum, w, i) => (passage.terms.has(wanted[i]!) ? sum + w : sum), 0) / total;
    const close = indexed
      .map((passage) => ({ passage, share: share(passage) }))
      .filter((candidate) => candidate.share >= MIN_SHARE)
      .sort((a, b) => b.share - a.share || a.passage.number - b.passage.number)
      .map(({ passage }) => passage);
    const [closest] = close;
    const best =
      closest && givesAnotherNumber(sentence, wanted, closest)
        ? close.find((passage) => canReplace(sentence, wanted, passage))
        : closest;
    return best && !contradicts(sentence, wanted, best) ? best.number : null;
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
