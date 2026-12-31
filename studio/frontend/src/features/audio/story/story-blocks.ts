// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import { NOT_LABELS, NOT_NAMES } from "./story-lexicon.ts";

export interface Block {
  kind: "text" | "heading" | "break";
  text: string;
  line?: number;
  label?: string;
  name?: string;
  runsOn?: true;
}
export interface BlockChapter {
  title: string | null;
  blocks: Block[];
}

const NUMBER =
  "(?:\\d{1,3}|[ivxlcdm]+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty(?:[- ]\\w+)?|thirty(?:[- ]\\w+)?|forty(?:[- ]\\w+)?|fifty|the first|the last)";
const CHAPTER = new RegExp(
  `^(?:chapter|part|book|act|scene|episode|kapitel|chapitre|capítulo|capitulo|capitolo|hoofdstuk|глава|rozdział)\\s+${NUMBER}\\b[\\s.:—–-]*(.*)$`,
  "iu",
);
const ALONE = /^(?:prologue|epilogue|foreword|preface|introduction|interlude|afterword|the end)[.:]?$/i;
const NUMBERED = /^(?:\d{1,3}|[IVXL]{1,6})[.):]?\s+(\p{Lu}[^.!?:;]{1,58})$/u;
const STAGE = /^(?:\([^()]*\)|\[[^[\]]*\])$/;
const THE_END = /^the end[.:]?$/i;
const LISTED = /^\d{1,3}[.)]\s/;
const BREAK = /^\s*(?:[*⁂#~•_=—–-]\s*){1,9}$/u;
const TIME = "(?:[[(]?\\d{1,2}:\\d{2}(?::\\d{2})?(?:[.,]\\d+)?[\\])]?\\s*[-–]?\\s*)?";
const NAME = "[\\p{Lu}\\p{Lo}\\d][\\p{L}\\p{M}\\d .'’&-]{0,38}?";
const ASIDE = "(?:\\s*[([][^)\\]\\n]{1,60}[)\\]])?";
const COLON = "(?:[:：](?:\\*\\*|__)?(?:\\s+|$)|(?:：|(?<=\\p{Lo}):)(?:\\*\\*|__)?(?!\\d))";
const LABEL = new RegExp(`^\\s*${TIME}(?:\\*\\*|__)?(${NAME})${ASIDE}\\s*(?:\\*\\*|__)?\\s*${COLON}`, "u");
const CAPS = new RegExp(`^\\s*(\\p{Lu}[\\p{Lu}\\p{M}\\d .'’-]{1,30}?)${ASIDE}\\s*[.:]\\s+(?=\\S)`, "u");
const CAPS_ALONE = new RegExp(`^\\s*(\\p{Lu}[\\p{Lu}\\p{M}\\d .'’-]{1,30}?)${ASIDE}\\s*$`, "u");

/** "小明说：" and "第一章：" are not names. */
const NO_NAME = /\p{Lo}[说說问問道答喊叫]$|\p{Lo}{2}想$|^第.{1,6}[章节節回话話幕部集]$|^제\s?\d+[장화부막]$/u;

const MAYBE_NAME = /\p{Lo}道$|^ورد(?:\s|$)/u;

const SMALL = /^(?:of|the|de|van|von|der|and|&|la|le|da|di)$/;

const isTold = (word: string) =>
  /^\p{Lo}/u.test(word) &&
  (NOT_LABELS.has(word) || (/^[وفו]/u.test(word) && NOT_LABELS.has(word.slice(1))));

function labelOf(line: string): { label: string; name: string; alone: boolean } | null {
  const match = LABEL.exec(line) ?? CAPS.exec(line);
  const alone = match ? null : CAPS_ALONE.exec(line);
  const found = match ?? alone;
  if (!found) return null;
  const name = found[1].trim();
  const words = name.split(/\s+/);
  if (words.length > 4 || !/\p{L}/u.test(name) || CHAPTER.test(name) || ALONE.test(name)) return null;
  if (!words.every((word, i) => /^[\p{Lu}\p{Lo}\d]/u.test(word) || (i > 0 && SMALL.test(word)))) return null;
  const first = words[0].toLowerCase();
  const named = MAYBE_NAME.test(name) && !/^["“‘«「『]/u.test(line.slice(found[0].length));
  if (!named && (NO_NAME.test(name) || words.some(isTold))) return null;
  if (NOT_LABELS.has(first) || (words.length === 1 && NOT_NAMES.has(first) && first !== "narrator" && first !== "a")) return null;
  if (alone && !/\p{Lu}{2}/u.test(name)) return null;
  return { label: found[0], name, alone: alone !== null };
}

/** labelOf must read the new label back, so a name it rejects ("Alice smith") gets its words capitalized. */
export function relabel(label: string, from: string, to: string): string {
  const name = labelOf(`${to}: `) ? to : to.replace(/(?<!\S)\p{Ll}/gu, (letter) => letter.toUpperCase());
  return label ? label.replace(from, () => name).replace(/(?<!：.*)[.:]?((?:\*\*|__)?)\s*$/, ":$1 ") : `${name}: `;
}

const ALL_BOLD = /^\s*(\*\*|__)(?!.*\1\s*\S).*[^\s:：]\1\s*$/;

function labelsIn(lines: readonly string[]): Set<string> {
  const counts = new Map<string, number>();
  const filled = lines.flatMap((line, i) => (line.trim() === "" ? [] : [{ line, heads: Boolean(lines[i + 1]?.trim()) }]));
  const all = filled.map(({ line }) => labelOf(line));
  const answers = all.some((one) => one?.name.toLowerCase() === "q");
  const found = all.flatMap((one, i) =>
    one && (one.name !== "A" || answers) && !(one.alone && (!filled[i + 1] || all[i + 1]))
      ? [{ key: one.name.toLowerCase(), alone: one.alone, heads: filled[i].heads, bold: ALL_BOLD.test(filled[i].line) }]
      : [],
  );
  for (const { key } of found) counts.set(key, (counts.get(key) ?? 0) + 1);
  const cues = found.some(({ alone, key }) => alone && (counts.get(key) ?? 0) >= 2);
  const titles = found.some(({ bold }) => !bold);
  const labels = found.filter(({ key, alone, bold }) => (cues || !alone) && !(bold && titles && counts.get(key) === 1));
  const labelled = labels.length;
  const mostly = labelled >= 2 && labelled / filled.length >= 0.4;
  const lone = labelled === 1 && filled.length <= 2 && all[0] !== null;
  return new Set(
    labels
      .filter(({ key, alone, heads }) => (counts.get(key) ?? 0) >= 2 || mostly || lone || (alone && heads))
      .map(({ key }) => key),
  );
}

function isWrapped(groups: readonly string[][]): boolean {
  const inside = groups.flatMap((lines) => lines.slice(0, -1)).filter((line) => line.trim() !== "");
  if (inside.length < 2) return false;
  const cut = inside.filter((line) => line.trim().length >= 40 && line.trim().length <= 110 && !/[.!?…:"”’»]\s*$/.test(line));
  return cut.length / inside.length >= 0.5;
}

const titleLike = (text: string) =>
  text.length <= 60 &&
  text.split(/\s+/).length <= 9 &&
  /^[\p{Lu}\d]/u.test(text) &&
  !/[.!?,:;…"”“»«]$/.test(text) &&
  !/^["“«„—–-]/.test(text);

interface Head {
  title: string;
  level: number;
}

function headingOf(text: string): Head | null {
  const marked = /^\s*(#{1,6})\s+(.+?)\s*#*\s*$/.exec(text);
  if (marked) return { title: marked[2].replace(/[*_]{1,2}/g, ""), level: marked[1].length };
  const bare = text.trim().replace(/^(\*\*|__)(.*)\1$/, "$2");
  if (bare.length > 90) return null;
  const chapter = CHAPTER.exec(bare);
  if (chapter && !/^\p{Ll}/u.test(chapter[1]) && !/[,;]$/.test(bare) && chapter[1].split(/\s+/).length <= 10)
    return { title: bare, level: 2 };
  return ALONE.test(bare) ? { title: bare, level: 2 } : null;
}

export function blocksOf(
  text: string,
  added: readonly string[] = [],
): { title: string | null; chapters: BlockChapter[]; script: boolean } {
  const lines = text.split("\n");
  const names = labelsIn(lines);
  const own = new Set(added.map((name) => name.toLowerCase()));
  const labelled = (line: string) => {
    const by = /^\s*([^:：\n]{1,60})[:：]\s*/.exec(line);
    return by && own.has(by[1].trim().toLowerCase()) ? { label: by[0], name: by[1].trim(), alone: false } : labelOf(line);
  };
  if (own.size > 0)
    for (const line of lines) {
      const name = labelled(line)?.name.toLowerCase();
      if (name && own.has(name)) names.add(name);
    }
  const groups: string[][] = [];
  const starts: number[] = [];
  let group: string[] = [];
  for (const [i, line] of [...lines, ""].entries()) {
    if (line.trim() !== "") group.push(line.trim());
    else if (group.length > 0) {
      starts.push(i - group.length);
      groups.push(group);
      group = [];
    }
  }
  const wrapped = isWrapped(groups);
  const blocks: (Block & { head?: Head })[] = [];
  for (const [index, own] of groups.entries()) {
    let said: Block | null = null;
    let after: Block | null = null;
    let joins = false;
    for (const [offset, line] of own.entries()) {
      const row = starts[index] + offset;
      const found = names.size > 0 ? labelled(line) : null;
      if (found && names.has(found.name.toLowerCase())) {
        after = null;
        said = {
          kind: "text",
          text: found.alone ? `${line} ` : line,
          label: found.alone ? `${line} ` : found.label,
          name: found.name,
          line: row,
        };
        blocks.push(said);
        continue;
      }
      const head = headingOf(line);
      if (head || BREAK.test(line)) {
        const starts = head && !THE_END.test(head.title) ? head : undefined;
        blocks.push(head ? { kind: "heading", text: head.title, head: starts } : { kind: "break", text: line });
        said = after = null;
        joins = false;
        continue;
      }
      if ((said ?? after) && STAGE.test(line)) {
        blocks.push({ kind: "text", text: line, runsOn: true });
        after ??= said;
        said = null;
        continue;
      }
      if (after) {
        said = { kind: "text", text: line, line: row, label: "", name: after.name, runsOn: true };
        after = null;
        blocks.push(said);
        continue;
      }
      if (said) {
        said.text += said.text.endsWith(" ") ? line : ` ${line}`;
        continue;
      }
      const last = blocks.at(-1);
      if (wrapped && joins && last) last.text += /\p{L}-$/u.test(last.text) ? line : ` ${line}`;
      else blocks.push({ kind: "text", text: line });
      joins = true;
    }
  }
  nameNumbered(blocks);
  nameTitles(blocks);
  return { ...chaptersOf(blocks), script: names.size > 0 };
}

/** "1. The Storm" is a chapter only when "2." follows. */
function nameNumbered(blocks: (Block & { head?: Head })[]) {
  const found = blocks.flatMap((block, i) => {
    const match = block.kind === "text" && !block.label && titleLike(block.text) ? NUMBERED.exec(block.text) : null;
    const next = blocks[i + 1]?.text ?? "";
    return match && next.length > block.text.length && !LISTED.test(next) ? [block] : [];
  });
  if (found.length < 2) return;
  for (const block of found) {
    block.kind = "heading";
    block.head = { title: block.text, level: 2 };
  }
}

function nameTitles(blocks: (Block & { head?: Head })[]) {
  const [first] = blocks;
  if (first?.kind === "text" && !first.label && blocks.length > 1 && titleLike(first.text)) {
    const next = blocks[1];
    if (next.kind === "heading" || next.label || next.text.length > first.text.length || /[.!?…"”]$/.test(next.text)) {
      first.kind = "heading";
      first.head = { title: first.text, level: 1 };
    }
  }
  blocks.forEach((block, i) => {
    const next = blocks[i + 1];
    if (!(block.head && CHAPTER.test(block.text)) || next?.kind !== "text" || next.label || !titleLike(next.text)) return;
    if (!blocks[i + 2] || titleLike(blocks[i + 2].text)) return;
    next.kind = "heading";
    block.head.title = `${block.head.title}: ${next.text}`;
  });
}

function chaptersOf(blocks: readonly (Block & { head?: Head })[]): { title: string | null; chapters: BlockChapter[] } {
  const heads = blocks.flatMap(({ head }) => (head ? [head] : []));
  const levels = [...new Set(heads.map(({ level }) => level))].sort((a, b) => a - b);
  const level = levels.find((one) => heads.filter((head) => head.level === one).length > 1) ?? levels.at(-1);
  const top = blocks[0]?.head;
  const title = top && (heads.length === 1 || top.level < (level ?? 0)) ? top.title : null;
  const chapters: BlockChapter[] = [{ title: null, blocks: [] }];
  for (const { head, ...block } of blocks) {
    const now = chapters[chapters.length - 1];
    if (head && head.level === level && heads.length > 1 && head !== (title ? top : null)) {
      const started = now.blocks.some(({ kind }) => kind === "text");
      if (started || now.title) chapters.push({ title: head.title, blocks: [block] });
      else {
        now.title = head.title;
        now.blocks.push(block);
      }
    } else now.blocks.push(block);
  }
  if (chapters.length > 1 && chapters[0].title === null) chapters[0].title = "Beginning";
  return { title, chapters: chapters.length > 1 || chapters[0].blocks.length > 0 ? chapters : [] };
}

export function tidyDocument(name: string, text: string): string {
  const clean = text.replace(/\r\n?/g, "\n");
  if (/\.pdf$/i.test(name))
    return clean
      .replace(/^\s*(?:page\s+)?[-–—]?\s*\d{1,4}\s*[-–—]?\s*$/gim, "")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  if (!/\.epub$/i.test(name)) return clean.trim();
  const sections = clean.split(/\n{2,}/);
  const heads = new Map<string, number>();
  for (const section of sections) {
    const [head] = section.split("\n", 1);
    heads.set(head, (heads.get(head) ?? 0) + 1);
  }
  return sections
    .map((section) => {
      const [head] = section.split("\n", 1);
      return head.length <= 80 && (heads.get(head) ?? 0) > 1 ? section.slice(head.length + 1) : section;
    })
    .filter((section) => section.trim() !== "")
    .join("\n\n");
}
