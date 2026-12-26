// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { escapeRegExp } from "../../lib/escape-regexp.ts";
import { isServerDocumentAttachmentName, isToolOnlyAttachmentName } from "./open-document-accept.ts";
import { isTextAttachmentName } from "./text-attachment-accept.ts";

const MAX_CHARS = 8000;
const GAP = " ?";
const NUMBER = "\\d{1,6}(?!\\d)";
// Keeps the search linear in a long paste.
const UP_TO = "{0,99}";
const DASH = "[-–—−~〜～]";
// "line 1,234" is one number: a comma before three digits does not separate.
const COMMA = "[&،、，]|,(?!\\d{3}(?!\\d))";
const LEAD_IN =
  "from|between|von|od|с|з|(?:no|nr|n|č)\\.|no|nr|n?[°º]|#|№|numbers?|num[eé]ro|n[uú]mero|nummer|nomor|numer|numara(?:sı)?|číslo|номер|số|thứ|ke|رقم|شماره|מספר|ה|संख्या|नंबर|ที่|หมายเลข|번호";
const LABEL = `${GAP}(?:(?:${LEAD_IN})-?)?${GAP}[:(]?${GAP}`;
// Unspaced scripts are excluded: "app.pyの3行目" still names app.py.
const NAME_CHAR = "(?![\\p{sc=Han}\\p{sc=Hira}\\p{sc=Kana}\\p{sc=Hang}\\p{sc=Thai}])[\\p{L}\\p{N}_]";
const WORD_START = "(?<![\\p{L}\\p{N}_./-])";

function lazy<T>(make: () => T): () => T {
  let value: T | undefined;
  return () => (value ??= make());
}

const NEVER = "(?!)";

const language = (line: string, start: string, before: string, between: string, after: string, to: string, and: string) => {
  const join = `(?:${GAP}(?:${COMMA}|${DASH}|${to}|${and})){1,2}${GAP}`;
  return {
    any: lazy(() => new RegExp(`${line}|${after}`, "u")),
    // "line 12 to line 40" sets group 1, "12th to 40th line" does not.
    numbers: lazy(() => {
      const wordFirst = `(${start}(?:${line}))${LABEL}${NUMBER}(?:${join}(?:${line})?${LABEL}${NUMBER})${UP_TO}`;
      const numberFirst = `${before}(?<!\\d[.,]?)${NUMBER}(?:${GAP}(?:${between})?${join}(?:${before})?${NUMBER})${UP_TO}`;
      return new RegExp(`${wordFirst}|${numberFirst}`, "gu");
    }),
    after: lazy(() => new RegExp(`${GAP}(?:${after})`, "uy")),
    to: lazy(() => new RegExp(`${DASH}|${to}`, "u")),
    and: lazy(() => new RegExp(`${COMMA}|${and}`, "u")),
  };
};

// [line, ordinal ending, to, and]: "line 90", "90th line", "lines 12 to 40", "lines 12 and 40".
const LANGUAGES = [
  ...[
    ["lines?", "st|nd|rd|th", "to|through|thru|until|till", "and|or"],
    ["zeilen?(?:nummer)?", "\\.", "bis(?: zur)?", "und|oder"],
    ["l[ií]neas?|linee|rengl[oó]n(?:es)?|rig(?:a|he)", "\\.?ª", "a(?: la|l|lla)?|hasta(?: la)?|fino a(?:lla)?", "y|ed?|o"],
    ["lignes?", "e|è?me|i[eè]me", "[àa]|jusqu['’]à(?: la)?", "et|ou"],
    ["linhas?", "ª", "[aà]|até(?: a)?", "e|ou"],
    ["regels?(?:nummer)?", "e|de|ste", "tot(?: en met)?|t/m", "en|of"],
    ["rad(?:en|er|erna)?(?:nummer)?", ":?[ea]", "till(?: och med)?|t\\.?o\\.?m\\.?", "och|eller"],
    ["lini\\p{L}*|wiersz\\p{L}*", "\\.", "do", "i|oraz|lub"],
    ["řád[ekc]\\p{L}*", "\\.", "až(?: do)?|do", "a|i|nebo"],
    ["стро(?:к|чк)\\p{L}*", "-?(?:[йяюе]|ой|ей|ая|ую)", "по|до", "и|или"],
    ["рядок|рядк\\p{L}*", "-?(?:й|го|му|ий|ого|ому)", "по|до", "і|й|та|або"],
    ["satır\\p{L}*", "\\.|numaralı|no['’]?lu", "ile|ila", "ve|veya"],
    ["dòng", "", "đến|tới", "và|hoặc"],
    ["baris", "", "sampai|hingga|s/d", "dan|atau"],
    ["(?:पंक्ति|लाइन)[\\p{L}\\p{M}]{0,12}", "वीं|वें|वी|वां|वाँ|वे", "से", "और|या"],
    ["\\p{L}{0,3}(?:[أا]?سطر|سطور)(?:\\u200c?های)?|خط(?:وط|\\u200c?های)?", "ا?م(?:ین)?", "[إا]لى|حتى|تا", "و|[أا]و|یا"],
    ["[א-ת]{0,3}שור(?:ה|ות)", "", "עד", "ו|או"],
  ].map(([line, ordinal, to, and]) => {
    const after = ordinal ? `(?:${ordinal})${GAP}(?:${line})(?!\\p{L}|${GAP}\\d)` : NEVER;
    const [toWord, andWord] = [to, and].map((word) => `(?<!\\p{L})(?:${word})(?!\\p{L})`);
    return language(line, WORD_START, WORD_START, ordinal, after, toWord, andWord);
  }),
  // [line, what stands before it, before each number, after each but the last, after the last, to, and]
  ...[
    ["บรรทัด", "", "", "", NEVER, "ถึง", "และ|หรือ"],
    ["行番号", "", "第? ?", "行目", "行目", "から", "と|及び|および"],
    ["行[号號]", "", "第 ?", "行(?!目)", "行(?!目)", "[到至]", "[和与與及跟或]"],
    // 실행, 여행 and 행사 contain 행, so only a particle may follow it.
    ["줄|행|라인", "(?<!\\p{L})", "", "번째?(?: ?(?:줄|행|라인))?|행", "(?:번째? ?)?(?:줄|행|라인)(?=[은는이가을를의에과와도만]|부터|까지|\\P{L}|$)", "부터|에서", "[과와]|및|이랑|하고"],
  ].map(([line, start, before, between, after, to, and]) => language(line, start, before, between, after, to, and)),
];
const NUMBER_END = /(?![\w%]|[.,]\d)/uy;

const matchesAt = (pattern: RegExp, text: string, index: number) => {
  pattern.lastIndex = index;
  return pattern.exec(text);
};

const ZEROS = ["٠", "۰", "०", "๐", "０"].map((zero) => zero.charCodeAt(0)).sort((a, b) => b - a);

const plainText = (text: string) =>
  text
    .replace(/[٠-٩۰-۹०-९๐-๙０-９]/g, (digit) => {
      const code = digit.charCodeAt(0);
      return String(code - (ZEROS.find((zero) => zero <= code) ?? code));
    })
    .replace(/[^\S\n]+/g, " ")
    .toLowerCase();

type Range = [first: number, last: number];
type Mention = { start: number; end: number; ranges: Range[] };

function mentionsIn(line: string, languages: typeof LANGUAGES): Mention[] {
  const mentions: Mention[] = [];
  for (const { numbers, after, to, and } of languages) {
    const pattern = numbers();
    for (let match = matchesAt(pattern, line, 0); match; match = pattern.exec(line)) {
      const { index, 1: word } = match;
      const tokens = [...match[0].matchAll(/\d+/g)].map(({ 0: digits, index: at }) => ({ value: Number(digits), start: index + at, end: index + at + digits.length }));
      const ends = ({ end }: { end: number }) => (word && matchesAt(NUMBER_END, line, end)) || matchesAt(after(), line, end);
      while (tokens.length > 0 && !ends(tokens.at(-1)!)) tokens.pop();
      // A word that starts no list may still end one: "lines 4th line".
      pattern.lastIndex = tokens.at(-1)?.end ?? (word ? index + word.length : pattern.lastIndex);
      if (tokens.length === 0) continue;
      const ranges: Range[] = [];
      for (const [i, { value, start }] of tokens.entries()) {
        const joined = i > 0 ? line.slice(tokens[i - 1].end, start) : "";
        // "tot en met" and "till och med" hold an "and" of their own.
        if (to().test(joined) && !and().test(joined.replace(to(), ""))) ranges.at(-1)![1] = value;
        else ranges.push([value, value]);
      }
      mentions.push({ start: index, end: word ? pattern.lastIndex : after().lastIndex, ranges: ranges.map(([a, b]) => (a <= b ? [a, b] : [b, a])) });
    }
  }
  return mentions.sort((a, b) => a.start - b.start);
}

const isDocumentName = (name: string) =>
  /.\.(?:pdf|docx|xlsx|pptx|html?|od[st]|rtf|ipynb)$/i.test(name) || isServerDocumentAttachmentName(name);

// `path` tells apart same-named project files.
type TextFile = { name: string; path?: string; pasted: boolean; lines: () => string[]; mention: () => RegExp };

const sameFile = (a: TextFile, b: TextFile) => a.name === b.name && (!a.path || !b.path || a.path === b.path);

function isAtPath({ path }: TextFile, folder: string, name: string) {
  if (!path || !folder) return true;
  const [typed, own] = [folder + name, path].map((full) => `/${plainText(full).replaceAll("\\", "/").replace(/^(?:\.*\/)+/, "")}`);
  return typed.endsWith(own) || own.endsWith(typed);
}

function wrappedFile(text: string, path?: string): TextFile | null {
  const found = /^<(attachment|pasted_text) name=([^\n]*?)(?: bytes=\d+)?>\n([\s\S]*)\n<\/\1>$/.exec(text);
  if (!found) return null;
  const [, tag, name, body] = found;
  // Extracted text lines are not the ones the user counts.
  if (isDocumentName(name)) return null;
  return {
    name,
    path,
    pasted: tag === "pasted_text",
    lines: lazy(() => body.replace(/\r?\n$/, "").split(/\r?\n/)),
    mention: lazy(() => new RegExp(`(?<!${NAME_CHAR}|[.-])${escapeRegExp(plainText(name))}(?!${NAME_CHAR}|\\.[\\p{L}\\p{N}])`, "gu")),
  };
}

type Placed = { start: number; end: number; file: TextFile };
type Beside = { place?: Placed; of?: boolean; other?: boolean };

const IN_FILE =
  /^(?:of|in|inside|from|at|von|aus|im|de|del|della|di|da|do|du|dans|em|en|van|uit|i|av|från|ur|z|ze|w|v|из|в|з|із|у|dari|của|trong|من|في|از|در)$/;

const trimName = (text: string) => text.replace(/\P{ASCII}+$/u, "").replace(/[,:.]+$/, "");
const isFileName = (text: string) => {
  const name = trimName(text);
  return (
    [name, name.replace(/\.\w+$/, "")].some(isTextAttachmentName) ||
    /(?:^|[/\\])\.[a-z][\w.-]*$/.test(name) ||
    isDocumentName(name) ||
    isToolOnlyAttachmentName(name)
  );
};

// "In the file x.py, what does ..."
const FILE_AHEAD = /(?<!\p{L})(\p{L}+) (?:\p{L}+ ){0,3}["'`(]*([^\s"'`()<>,;:?!]+)["'`)]*(?: \p{L}+)?, [^.?!;]*$/u;
const NEXT_NAME = /^(["'`)\s:,]*)((?:\p{L}+ )?)(["'`(]*)((?:[a-z]:(?=[\\/]))?[^\s"'`()<>,;:?!]+)/u;
// "x.sh: line 12:", "x.php on line 12", `File "x.py", line 12`
const LAST_NAME = /$(?<=([^\s"'`()<>]+)(["'`)]*[,:]?(?: (?:on|at))? ?))/;
const QUOTED_NAME = /$(?<=["']([^"']+)(["'], ?))/;

function fileBeside(line: string, { start, end }: Mention, attached: Placed[]): Beside {
  const placeAt = (from: number, to: number) => attached.find((place) => place.start < to && from < place.end);
  const nameAfter = (from: number) => {
    const [all = "", gap = "", word = "", quote = "", name = ""] = NEXT_NAME.exec(line.slice(from, end + 200)) ?? [];
    return { gap, word, name, wordEnd: from + gap.length + word.length, place: placeAt(from + gap.length + word.length + quote.length, from + all.length) };
  };
  const next = nameAfter(end);
  if (IN_FILE.test(next.word.trim()) && !/[,:]/.test(next.gap)) {
    if (next.place) return { place: next.place, of: true };
    if (isFileName(next.name) || /\w\.[a-z]\w+$/.test(trimName(next.name))) return { other: true };
    // "of the file x.py", "in my other x.py"
    for (let [later, words] = [nameAfter(next.wordEnd), 1]; later.word && words <= 3; later = nameAfter(later.wordEnd), words += 1) {
      if (later.gap || later.place) break;
      if (isFileName(later.name)) return { other: true };
    }
  }
  const before = line.slice(Math.max(0, start - 200), start);
  const [, ahead = "", earlier = ""] = (attached.length === 0 && FILE_AHEAD.exec(before)) || [];
  if (IN_FILE.test(ahead) && isFileName(earlier)) return { other: true };
  const quoted = QUOTED_NAME.exec(before);
  const [, last, tail] = quoted ?? LAST_NAME.exec(before) ?? ["", "", ""];
  const lastEnd = start - tail.length - last.length + trimName(last).length;
  const place = attached.find((file) => file.start < lastEnd && lastEnd <= file.end && (!quoted || /["'/\\]/.test(line[file.start - 1])));
  if (place) return { place };
  return { other: Boolean(quoted) || isFileName(last) || (!next.place && isFileName(next.name) && (!next.word || attached.length === 0)) };
}

const FOLDER = /(?:[^\s"'`()<>,;:/\\]*[/\\])*$/;

// The longest name wins; app.py and App.py tie and both count.
function placesOf(text: string, files: TextFile[]) {
  let from = 0;
  let covered = 0;
  return files
    .flatMap((file) =>
      [...text.matchAll(file.mention())]
        .filter(({ 0: name, index }) => !file.path || isAtPath(file, FOLDER.exec(text.slice(Math.max(0, index - 200), index))![0], name))
        .map(({ 0: name, index }) => ({ file, start: index, end: index + name.length })),
    )
    .sort((a, b) => a.start - b.start || b.end - a.end)
    .filter(({ start, end }) => {
      if (start < covered && (start !== from || end !== covered)) return false;
      [from, covered] = [start, end];
      return true;
    });
}

const SHORTHAND = new RegExp(`(?::|\\(|[\\s,:#]*l)(${NUMBER})(?:-l?(${NUMBER}))?`, "uy");

const filesIn = (places: Placed[]) => [...new Set(places.map(({ file }) => file))];

const LIST_GAP = lazy(() => new RegExp(`^["'\`)\\s,&]*(?:${LANGUAGES.map(({ and }) => and().source).join("|")})?["'\`(\\s]*$`, "u"));

// With "of", a mention means the file beside it and those listed with it; else alternating files and mentions pair up, or mean all.
function filesOf(line: string, mentions: Map<Mention, Beside>, places: Placed[], files: TextFile[]): Map<Mention, TextFile[]> {
  const besides = [...mentions.values()];
  if (besides.some(({ of }) => of)) {
    const linked = (i: number) => i > 0 && i < places.length && LIST_GAP().test(line.slice(places[i - 1].end, places[i].start));
    const free = (i: number) => !besides.some(({ place }) => place === places[i]);
    const listed = ({ place, of }: Beside) => {
      if (!place) return files;
      let first = places.indexOf(place);
      let last = first;
      if (of) while (linked(last + 1) && free(last + 1)) last += 1;
      else while (linked(first) && free(first - 1)) first -= 1;
      return filesIn(places.slice(first, last + 1));
    };
    return new Map([...mentions].map(([mention, beside]) => [mention, listed(beside)]));
  }
  const runs: (Placed | Mention)[][] = [];
  for (const item of [...places, ...mentions.keys()].sort((a, b) => a.start - b.start)) {
    if (runs.length === 0 || "file" in runs.at(-1)![0] !== "file" in item) runs.push([]);
    runs.at(-1)!.push(item);
  }
  const near = (i: number) => (runs.length % 2 ? files : filesIn(runs[i ^ 1] as Placed[]));
  return new Map(runs.flatMap((run, i) => run.flatMap((item) => ("file" in item ? [] : [[item, near(i)] as const]))));
}

// Undefined when only other files are meant. `elsewhere`: lines of the longest later snippet, which unnamed lines may mean.
function namedLines(text: string, places: Placed[], current: TextFile[], elsewhere: number) {
  const wanted = new Map<TextFile, Range[]>();
  const want = (targets: TextFile[], ranges: Range[]) => {
    for (const range of ranges.filter(([, last]) => last > 0)) {
      const having = targets.filter((file) => range[0] <= file.lines().length);
      for (const file of having.length > 0 ? having : targets) (wanted.get(file) ?? wanted.set(file, []).get(file)!).push(range);
    }
  };
  for (const { file, end } of places) {
    const [, first, last = first] = matchesAt(SHORTHAND, text, end) ?? [];
    if (first) want([file], [[Number(first), Number(last)]]);
  }
  const named = filesIn(places);
  const languages = LANGUAGES.filter(({ any }) => any().test(text));
  let others = 0;
  for (const line of languages.length > 0 ? text.split("\n") : []) {
    const mentions = mentionsIn(line, languages);
    if (mentions.length === 0) continue;
    const onLine = placesOf(line, named);
    // The file of "a.py:3" already has its line.
    const free = onLine.filter(({ end }) => !matchesAt(SHORTHAND, line, end));
    const beside = free.length > 0 ? free : onLine;
    const own = new Map(mentions.map((mention) => [mention, fileBeside(line, mention, beside)] as const).filter(([, { other }]) => !other));
    others += mentions.length - own.size;
    const targets = beside.length > 0 ? filesIn(beside) : named.length > 0 ? named : current;
    for (const [{ ranges }, owners] of filesOf(line, own, beside, targets)) {
      want(owners, named.length > 0 ? ranges : ranges.filter(([, last]) => last > elsewhere));
    }
  }
  return others > 0 && wanted.size === 0 && named.length === 0 ? undefined : wanted;
}

function excerpts(wanted: Map<TextFile, Range[]>): string {
  let room = MAX_CHARS;
  const blocks: string[] = [];
  for (const [file, ranges] of wanted) {
    const lines = file.lines();
    const parts: string[] = [];
    let next = 1;
    for (const [from, to] of ranges.sort((a, b) => a[0] - b[0] || b[1] - a[1])) {
      const shown: string[] = [];
      const first = Math.max(from, next);
      for (let left = room; first + shown.length <= Math.min(to, lines.length) && left > 0; left -= shown.at(-1)!.length + 1) {
        shown.push(lines[first + shown.length - 1].slice(0, left));
      }
      next = first + shown.length;
      const text = shown.join("\n");
      let part = `${shown.length === 1 ? `Line ${first}` : `Lines ${first}-${next - 1}`}:\n${text.trim() ? text : "(empty)"}`;
      if (from > lines.length) part = `There is no line ${from}. The last line is ${lines.length}.`;
      else if (shown.length === 0) continue;
      if (room <= 0 || parts.includes(part)) continue;
      parts.push(part);
      room -= part.length + 1;
    }
    if (parts.length > 0) blocks.push(`<attachment_lines name=${file.path ?? file.name}>\n${parts.join("\n")}\n</attachment_lines>`);
  }
  return blocks.join("\n");
}

export type MessageWithFiles = {
  readonly role: string;
  readonly content: readonly unknown[];
  readonly attachments?: readonly unknown[];
  readonly createdAt?: Date;
};

const CODE_BLOCK = /^[ \t]*(`{3,}|~{3,}).*\n([\s\S]*?)(?:^[ \t]*\1|(?![\s\S]))/gm;
const longestCodeBlock = (text: string) =>
  Math.max(0, ...[...text.matchAll(CODE_BLOCK)].map(([, , body]) => body.replace(/\n$/, "").split("\n").length));

const textsOf = (parts: readonly unknown[] | undefined) =>
  (parts ?? []).map((part) => (part as { text?: string }).text ?? "");

// Results of edit_file and browser_edit_file after a change.
const EDITED = /^(?:(?:Edited|Created) ([^\n]+) \(\d+ (?:replacement|line)s?\)|<untrusted_web_content>\nFile: ([^\n]+)\nEdited from line )/;

function editedFiles(parts: readonly unknown[]): string[] {
  return (parts as { toolName?: string; result?: unknown }[]).flatMap(({ toolName, result }) => {
    if (toolName !== "edit_file" && toolName !== "browser_edit_file") return [];
    const text = typeof result === "string" ? result : (result as { text?: unknown } | null | undefined)?.text;
    const found = typeof text === "string" ? EDITED.exec(text) : null;
    return found ? [found[1] ?? found[2]] : [];
  });
}

// Models miscount lines, so named lines are sent again with their numbers.
export function addNamedLines<M extends MessageWithFiles>(messages: M[], earlier: readonly MessageWithFiles[] = []) {
  let files: TextFile[] = [];
  let current: TextFile[] = [];
  let elsewhere = 0;
  const read = (message: MessageWithFiles): Map<TextFile, Range[]> | undefined => {
    const isUser = message.role === "user";
    const documents = ((isUser && message.attachments) || []) as { type?: string; content?: readonly unknown[]; projectPlace?: { file: string } }[];
    const sent = documents
      .filter(({ type }) => type === "document")
      .flatMap(({ content, projectPlace }) => textsOf(content).map((text) => ({ text, path: projectPlace?.file })))
      .filter(({ text }) => text && !text.startsWith("<document_annotations "))
      .map(({ text, path }) => wrappedFile(text, path));
    const own = sent.filter((file) => file !== null);
    let latest: TextFile[] = [];
    if (sent.length > 0) {
      files = [...files.filter((file) => !own.some((newer) => sameFile(newer, file))), ...own];
      const attached = own.filter((file) => !file.pasted);
      // "line 90" right after a notebook or PDF is about that, not an earlier file.
      latest = current = attached.length > 0 || sent.includes(null) ? attached : own;
      elsewhere = 0;
    }
    if (files.length === 0) return;
    const typed = textsOf(message.content).join("\n");
    if (!isUser) {
      elsewhere = Math.max(elsewhere, longestCodeBlock(typed));
      // An edited file's attached text is stale.
      const edited = editedFiles(message.content).map((path) => /^(.*[\\/])?(.*)$/.exec(path)!);
      const stale = files.filter((file) => edited.some(([, folder = "", name]) => name === file.name && isAtPath(file, folder, name)));
      if (current.some((file) => stale.includes(file))) current = [];
      files = files.filter((file) => !stale.includes(file));
      return;
    }
    const count = typed.trim().split("\n").length;
    if (count > 1) elsewhere = Math.max(elsewhere, count);
    const text = plainText(typed);
    const places = placesOf(text, files);
    const named = filesIn(places);
    // "the same file" means the file just named, or one sent with that question.
    if (named.length > 0) current = latest.some((file) => named.includes(file)) ? named : [...latest, ...named];
    if (!/\d/.test(text)) return;
    const wanted = namedLines(text, places, current, elsewhere);
    if (!wanted) current = [];
    return wanted;
  };
  let next = 0;
  let ownTarget = false;
  for (const [index, message] of messages.entries()) {
    // A file sent later must not change what an answered question was about.
    while (message.role === "user" && next < earlier.length && !(earlier[next].createdAt! > message.createdAt!)) {
      const [target, snippet] = [current, elsewhere];
      read(earlier[next++]);
      // The file this chat is about stays, in its newest version.
      if (ownTarget) [current, elsewhere] = [files.filter((file) => target.some((own) => sameFile(own, file))), snippet];
    }
    const before = current;
    const wanted = read(message);
    ownTarget ||= current !== before || (wanted?.size ?? 0) > 0;
    const text = wanted && excerpts(wanted);
    if (!text) continue;
    const lines = { id: "named-lines", type: "document", name: "", content: [{ type: "text", text }] };
    messages[index] = { ...message, attachments: [...(message.attachments ?? []), lines] };
  }
}
