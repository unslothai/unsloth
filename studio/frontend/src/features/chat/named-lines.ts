// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { escapeRegExp } from "../../lib/escape-regexp.ts";
import { isServerDocumentAttachmentName, isToolOnlyAttachmentName } from "./open-document-accept.ts";
import { isTextAttachmentName } from "./text-attachment-accept.ts";

const MAX_CHARS = 8000;
// The text is squashed first, so one optional space is any gap.
const GAP = " ?";
const NUMBER = "\\d{1,6}(?!\\d)";
const DASH = "[-–—−~〜～]";
// "line 1,234" is one number, so a comma right before three digits does not separate two.
const COMMA = "[&،、，]|,(?!\\d{3}(?!\\d))";
const LEAD_IN =
  "from|between|von|od|с|з|(?:no|nr|n|č)\\.|no|nr|n?[°º]|#|№|numbers?|num[eé]ro|n[uú]mero|nummer|nomor|numer|numara(?:sı)?|číslo|номер|số|thứ|ke|رقم|شماره|מספר|ה|संख्या|नंबर|ที่|หมายเลข|번호";
const LABEL = `${GAP}(?:(?:${LEAD_IN})-?)?${GAP}[:(]?${GAP}`;
// Scripts written without spaces: "app.pyの3行目" still names app.py.
const NAME_CHAR = "(?![\\p{sc=Han}\\p{sc=Hira}\\p{sc=Kana}\\p{sc=Hang}\\p{sc=Thai}])[\\p{L}\\p{N}_]";
const WORD_START = "(?<![\\p{L}\\p{N}_./-])";

type Language = {
  line: string;
  before: string;
  between: string;
  after: string;
  to: string;
  and: string;
  spaced: boolean;
};

// [line, ordinal ending, to, and]: "line 90", "90th line", "lines 12 to 40", "lines 12 and 40".
const SPACED_LANGUAGES = [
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
].map(([line, ordinal, to, and]): Language => ({
  line,
  before: "",
  between: ordinal,
  after: ordinal && `(?:${ordinal})${GAP}(?:${line})(?!\\p{L}|${GAP}\\d)`,
  to: `(?:${to})(?!\\p{L})`,
  and: `(?:${and})(?!\\p{L})`,
  spaced: true,
}));
// 실행 (run), 여행 (travel) and 행사 (event) hold the word for line, so only a particle may follow it.
const KOREAN_LINE = "(?:줄|행|라인)(?=[은는이가을를의에과와도만]|부터|까지|\\P{L}|$)";
// [word before the number, before each number, after each number, after the last number, to, and]
const UNSPACED_LANGUAGES = [
  ["บรรทัด", "", "", "", "ถึง", "และ|หรือ"],
  ["行番号", "第?", "行目", "行目", "から", "と|及び|および"],
  ["行[号號]", "第", "行", "行", "[到至]", "[和与與及跟或]"],
  ["(?<!\\p{L})(?:줄|행|라인)", "", "번째?(?: ?(?:줄|행|라인))?|행", `번째? ?${KOREAN_LINE}|${KOREAN_LINE}`, "부터|에서", "[과와]|및|이랑|하고"],
].map(([line, before, between, after, to, and]): Language => ({ line, before, between, after, to, and, spaced: false }));
const LANGUAGES = [...SPACED_LANGUAGES, ...UNSPACED_LANGUAGES];

// Compiled on first use: a chat with no file and no number never needs them.
function lazy<T>(make: () => T): () => T {
  let value: T | undefined;
  return () => (value ??= make());
}

// One group per language, so the group that matched tells the language.
const groups = (sources: string[]) => sources.map((source) => `(${source || "(?!)"})`).join("|");

const lineThenNumber = lazy(() => {
  const [spaced, unspaced] = [SPACED_LANGUAGES, UNSPACED_LANGUAGES].map((languages) => groups(languages.map(({ line }) => line)));
  return new RegExp(`(?:${WORD_START}(?:${spaced})|${unspaced})${LABEL}(${NUMBER})`, "gu");
});
const numberThenLine = lazy(
  () => new RegExp(`(?<!\\d)${NUMBER}${GAP}(?:${groups(LANGUAGES.map(({ after }) => after))})`, "gu"),
);
const WORDS = LANGUAGES.map(({ line, before, between, to, and, spaced }) =>
  lazy(() => {
    const join = `(?:${GAP}(?:${COMMA}|${DASH}|${to}|${and})){1,2}${GAP}`;
    return {
      nextNumber: new RegExp(`${join}(?:${line})?${LABEL}(${NUMBER})`, "uy"),
      joinsNumber: new RegExp(`(?<!\\d{7})${GAP}(?:${between})?${join}(?:${before})?${GAP}(?=\\d)`, "uy"),
      canStart: new RegExp(`(?<!\\d[.,])${spaced ? WORD_START : `(?<=(${before}${GAP}))`}`, "uy"),
      to: new RegExp(`${DASH}|${spaced ? "(?<!\\p{L})" : ""}(?:${to})`, "u"),
      and: new RegExp(`${COMMA}|${spaced ? "(?<!\\p{L})" : ""}(?:${and})`, "u"),
    };
  }),
);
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
type Token = { value: number; start: number; end: number };
type Mention = { start: number; end: number; ranges: Range[] };

function rangesOf(line: string, numbers: Token[], language: number): Range[] {
  const ranges: Range[] = [];
  for (const [index, { value, start }] of numbers.entries()) {
    const joined = index > 0 ? line.slice(numbers[index - 1].end, start) : "";
    const last = ranges.at(-1);
    const { to, and } = WORDS[language]();
    // "tot en met" and "till och med" hold an "and" of their own.
    if (last && to.test(joined) && !and.test(joined.replace(to, ""))) last[1] = value;
    else ranges.push([value, value]);
  }
  return ranges.map(([a, b]) => (a <= b ? [a, b] : [b, a]));
}

const languageOf = (match: RegExpExecArray) => match.slice(1, LANGUAGES.length + 1).findIndex((group) => group !== undefined);

function linesAfterWord(line: string): Mention[] {
  const mentions: Mention[] = [];
  const pattern = lineThenNumber();
  pattern.lastIndex = 0;
  for (let match = pattern.exec(line); match; match = pattern.exec(line)) {
    const language = languageOf(match);
    const { nextNumber } = WORDS[language]();
    const numbers: Token[] = [];
    let whole = 0;
    let next: RegExpExecArray | null = match;
    let end = pattern.lastIndex;
    while (next) {
      const digits = next.at(-1)!;
      numbers.push({ value: Number(digits), start: end - digits.length, end });
      if (matchesAt(NUMBER_END, line, end)) whole = numbers.length;
      next = matchesAt(nextNumber, line, end);
      if (next) end = nextNumber.lastIndex;
    }
    if (whole > 0) {
      const named = numbers.slice(0, whole);
      mentions.push({ start: match.index, end: named.at(-1)!.end, ranges: rangesOf(line, named, language) });
    }
    pattern.lastIndex = end;
  }
  return mentions;
}

function linesBeforeWord(line: string): Mention[] {
  const pattern = numberThenLine();
  pattern.lastIndex = 0;
  let match = pattern.exec(line);
  if (!match) return [];
  const tokens = [...line.matchAll(/\d+/g)].map(
    ({ 0: digits, index }): Token => ({ value: Number(digits), start: index, end: index + digits.length }),
  );
  const lists: { language: number; last: number; start: number; end: number; numbers: Token[] }[] = [];
  const latest = new Map<number, (typeof lists)[number]>();
  for (let token = 0; match; match = pattern.exec(line)) {
    while (tokens[token].start < match.index) token += 1;
    const language = languageOf(match);
    const { joinsNumber, canStart } = WORDS[language]();
    const before = latest.get(language);
    let first = token;
    while (first > 0 && first - 1 !== before?.last && matchesAt(joinsNumber, line, tokens[first - 1].end)) first -= 1;
    const list =
      before && first - 1 === before.last && matchesAt(joinsNumber, line, tokens[first - 1].end)
        ? before
        : { language, last: token, start: 0, end: 0, numbers: [] };
    if (list !== before) lists.push(list);
    for (const number of tokens.slice(first, token + 1)) {
      if (list.numbers.length === 0) {
        const starts = matchesAt(canStart, line, number.start);
        if (!starts) continue;
        list.start = number.start - (starts[1]?.length ?? 0);
      }
      list.numbers.push(number);
    }
    list.last = token;
    list.end = pattern.lastIndex;
    latest.set(language, list);
  }
  return lists
    .filter(({ numbers }) => numbers.length > 0)
    .map(({ language, numbers, start, end }) => ({ start, end, ranges: rangesOf(line, numbers, language) }));
}

const isDocumentName = (name: string) =>
  /.\.(?:pdf|docx|xlsx|pptx|html?|od[st]|rtf|ipynb)$/i.test(name) || isServerDocumentAttachmentName(name);

// `path`: where a project file is, as src/config.py and tests/config.py are both attached as config.py.
type TextFile = { name: string; path?: string; pasted: boolean; lines: () => string[]; mention: () => RegExp };

const sameFile = (a: TextFile, b: TextFile) => a.name === b.name && (!a.path || !b.path || a.path === b.path);

// Whether "src/config.py" or "/home/me/app/src/config.py" can be this file; `name` is its last part.
function isAtPath({ path }: TextFile, folder: string, name: string) {
  if (!path || !folder) return true;
  const [typed, own] = [folder + name, path].map((full) => `/${plainText(full).replaceAll("\\", "/").replace(/^(?:\.*\/)+/, "")}`);
  return typed.endsWith(own) || own.endsWith(typed);
}

function wrappedFile(text: string, path?: string): TextFile | null {
  const found = /^<(attachment|pasted_text) name=([^\n]*?)(?: bytes=\d+)?>\n([\s\S]*)\n<\/\1>$/.exec(text);
  if (!found) return null;
  const [, tag, name, body] = found;
  // Their text is extracted, so its lines are not the ones the user counts.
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
// The attached file right beside a mention, or "other" for a file that is not attached.
type Beside = { place?: Placed; of?: boolean; other?: boolean };

const IN_FILE =
  /^(?:of|in|inside|from|at|von|aus|im|de|del|della|di|da|do|du|dans|em|en|van|uit|i|av|från|ur|z|ze|w|v|из|в|з|із|у|dari|của|trong|من|في|از|در)$/;

// app.py.bak is a file too, and so is the one in "other.pyの".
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

// "of the file x.py", "in my other x.py"
const FILE_AFTER_WORDS = /^(?:\p{L}+ ){1,3}["'`(]*([^\s"'`()<>,;:?!]+)/u;
// "In the file x.py, what does ..."
const FILE_AHEAD = /(?<!\p{L})(\p{L}+) (?:\p{L}+ ){0,3}["'`(]*([^\s"'`()<>,;:?!]+)["'`)]*(?: \p{L}+)?, [^.?!;]*$/u;

// `File "x.py", line 12`, `x.sh: line 12:`, `x.php on line 12`, `line 12 of x.py`
function fileBeside(line: string, { start, end }: Mention, attached: Placed[]): Beside {
  const before = line.slice(Math.max(0, start - 200), start);
  const [, gap = "", word = "", quote = "", next = ""] =
    /^(["'`)\s:,]*)((?:\p{L}+ )?)(["'`(]*)((?:[a-z]:(?=[\\/]))?[^\s"'`()<>,;:?!]+)/u.exec(line.slice(end, end + 200)) ?? [];
  const nextStart = end + gap.length + word.length + quote.length;
  const nextPlace = attached.find((place) => place.start < nextStart + next.length && nextStart < place.end);
  if (IN_FILE.test(word.trim()) && !/[,:]/.test(gap) && (nextPlace || isFileName(next) || /\w\.[a-z]\w+$/.test(trimName(next)))) return nextPlace ? { place: nextPlace, of: true } : { other: true };
  const later = IN_FILE.test(word.trim()) && !/[,:]/.test(gap) ? FILE_AFTER_WORDS.exec(line.slice(nextStart - quote.length, end + 200)) : null;
  const laterEnd = nextStart - quote.length + (later?.[0].length ?? 0);
  if (later && isFileName(later[1]) && !attached.some((place) => place.start < laterEnd && laterEnd - later[1].length < place.end)) return { other: true };
  const [, ahead = "", earlier = ""] = (attached.length === 0 && FILE_AHEAD.exec(before)) || [];
  if (IN_FILE.test(ahead) && isFileName(earlier)) return { other: true };
  const quoted = /$(?<=["']([^"']+)(["'], ?))/.exec(before);
  const [, last, tail] = quoted ?? /$(?<=([^\s"'`()<>]+)(["'`)]*[,:]?(?: (?:on|at))? ?))/.exec(before) ?? ["", "", ""];
  const lastEnd = start - tail.length - last.length + trimName(last).length;
  const place = attached.find((file) => file.start < lastEnd && lastEnd <= file.end && (!quoted || /["'/\\]/.test(line[file.start - 1])));
  if (place) return { place };
  return { other: Boolean(quoted) || isFileName(last) || (!nextPlace && isFileName(next) && (!word || attached.length === 0)) };
}

const FOLDER = /(?:[^\s"'`()<>,;:/\\]*[/\\])*$/;

// "my app.py" does not also name app.py, so the longest name wins. app.py and App.py tie and both count.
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

// main.py:90, main.py(90,5), main.py#L12-L40
const SHORTHAND = new RegExp(`(?::|\\(|[\\s,:#]*l)(${NUMBER})(?:-l?(${NUMBER}))?`, "uy");

const filesIn = (places: Placed[]) => [...new Set(places.map(({ file }) => file))];

const LIST_GAP = lazy(() => new RegExp(`^["'\`)\\s,&]*(?:${LANGUAGES.map(({ and }) => and).join("|")})?["'\`(\\s]*$`, "u"));

// "of a.py and b.py", "a.py and b.py line 3", up to a file beside another line
function listedWith(line: string, places: Placed[], { place, of }: Beside, taken: Set<Placed | undefined>): Placed[] {
  let [first, last] = [places.indexOf(place!), places.indexOf(place!)];
  const joined = (index: number, next: number) =>
    index > 0 && index < places.length && !taken.has(places[next]) && LIST_GAP().test(line.slice(places[index - 1].end, places[index].start));
  if (of) while (joined(last + 1, last + 1)) last += 1;
  else while (joined(first, first - 1)) first -= 1;
  return places.slice(first, last + 1);
}

// With an "of", each mention means the file beside it: "line 3 of a.py against b.py line 4". Else files and mentions that
// take turns pair up in order: "in a.py line 3 and in b.py line 4". Any other mention means every file.
function filesOf(line: string, mentions: Map<Mention, Beside>, places: Placed[], files: TextFile[]): Map<Mention, TextFile[]> {
  if ([...mentions.values()].some(({ of }) => of)) {
    const taken = new Set([...mentions.values()].map(({ place }) => place));
    return new Map([...mentions].map(([mention, beside]) => [mention, beside.place ? filesIn(listedWith(line, places, beside, taken)) : files]));
  }
  const fileRuns: Placed[][] = [];
  const mentionRuns: Mention[][] = [];
  let previous: Placed | Mention | undefined;
  for (const item of [...places, ...mentions.keys()].sort((a, b) => a.start - b.start)) {
    const starts = !previous || "file" in previous !== "file" in item;
    if (starts) ("file" in item ? fileRuns : mentionRuns).push([]);
    if ("file" in item) fileRuns.at(-1)!.push(item);
    else mentionRuns.at(-1)!.push(item);
    previous = item;
  }
  const paired = fileRuns.length === mentionRuns.length;
  return new Map(mentionRuns.flatMap((run, index) => run.map((mention) => [mention, paired ? filesIn(fileRuns[index]) : files] as const)));
}

// `elsewhere`: the lines of the longest snippet or code block since the file, which an unnamed line may be about.
function namedLines(typed: string, files: TextFile[], current: TextFile[], elsewhere: number) {
  const text = plainText(typed);
  const wanted = new Map<TextFile, Range[]>();
  const want = (targets: TextFile[], ranges: Range[]) => {
    for (const range of ranges) {
      if (range[1] < 1) continue;
      const having = targets.filter((file) => range[0] <= file.lines().length);
      for (const file of having.length > 0 ? having : targets) {
        if (!wanted.has(file)) wanted.set(file, []);
        wanted.get(file)!.push(range);
      }
    }
  };
  const places = placesOf(text, files);
  for (const { file, end } of places) {
    const [, first, last = first] = matchesAt(SHORTHAND, text, end) ?? [];
    if (first) want([file], [[Number(first), Number(last)]]);
  }
  const named = filesIn(places);
  let others = 0;
  for (const line of text.split("\n")) {
    const mentions = [...linesAfterWord(line), ...linesBeforeWord(line)];
    if (mentions.length === 0) continue;
    const onLine = placesOf(line, named);
    // The file of "a.py:3" already has its line.
    const free = onLine.filter(({ end }) => !matchesAt(SHORTHAND, line, end));
    const beside = free.length > 0 ? free : onLine;
    const own = new Map(mentions.map((mention) => [mention, fileBeside(line, mention, beside)] as const).filter(([, { other }]) => !other));
    others += mentions.length - own.size;
    const targets = beside.length > 0 ? filesIn(beside) : named.length > 0 ? named : current;
    const owners = filesOf(line, own, beside, targets);
    for (const mention of own.keys()) {
      want(owners.get(mention)!, named.length > 0 ? mention.ranges : mention.ranges.filter(([, last]) => last > elsewhere));
    }
  }
  // Then "the same file" is not an attached one.
  const leaves = others > 0 && wanted.size === 0 && named.length === 0;
  return { wanted, leaves };
}

function excerpts(wanted: Map<TextFile, Range[]>): string {
  let room = MAX_CHARS;
  const blocks = [...wanted].flatMap(([file, ranges]) => {
    const lines = file.lines();
    const parts = new Set<string>();
    const add = (part: string) => {
      if (!parts.has(part)) room -= part.length + 1;
      parts.add(part);
    };
    let next = 1;
    for (const [from, to] of ranges.sort((a, b) => a[0] - b[0])) {
      if (room <= 0) break;
      if (from > lines.length) {
        add(`There is no line ${from}. The last line is ${lines.length}.`);
        continue;
      }
      const first = Math.max(from, next);
      const shown: string[] = [];
      let left = room;
      while (first + shown.length <= Math.min(to, lines.length) && left > 0) {
        shown.push(lines[first + shown.length - 1].slice(0, left));
        left -= shown.at(-1)!.length + 1;
      }
      if (shown.length === 0) continue;
      next = first + shown.length;
      const text = shown.join("\n");
      add(`${shown.length === 1 ? `Line ${first}` : `Lines ${first}-${next - 1}`}:\n${text.trim() ? text : "(empty)"}`);
    }
    return parts.size > 0 ? [`<attachment_lines name=${file.path ?? file.name}>\n${[...parts].join("\n")}\n</attachment_lines>`] : [];
  });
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

// What edit_file and browser_edit_file answer once a file has changed.
const EDITED = /^(?:(?:Edited|Created) ([^\n]+) \(\d+ (?:replacement|line)s?\)|<untrusted_web_content>\nFile: ([^\n]+)\nEdited from line )/;

function editedFiles(parts: readonly unknown[]): string[] {
  return (parts as { toolName?: string; result?: unknown }[]).flatMap(({ toolName, result }) => {
    if (toolName !== "edit_file" && toolName !== "browser_edit_file") return [];
    const text = typeof result === "string" ? result : (result as { text?: unknown } | null | undefined)?.text;
    const found = typeof text === "string" ? EDITED.exec(text) : null;
    return found ? [found[1] ?? found[2]] : [];
  });
}

// Models miscount lines, so a question that names some gets their text again under their number.
export function addNamedLines<M extends MessageWithFiles>(messages: M[], earlier: readonly MessageWithFiles[] = []) {
  let files: TextFile[] = [];
  let current: TextFile[] = [];
  let sent: TextFile[] = [];
  let elsewhere = 0;
  const readFiles = (message: MessageWithFiles) => {
    const documents = ((message.attachments ?? []) as { type?: string; content?: readonly unknown[]; projectPlace?: { file: string } }[])
      .filter(({ type }) => type === "document")
      .flatMap(({ content, projectPlace }) => textsOf(content).map((text) => ({ text, path: projectPlace?.file })))
      .filter(({ text }) => text && !text.startsWith("<document_annotations "));
    sent = [];
    if (documents.length === 0) return;
    const read = documents.map(({ text, path }) => wrappedFile(text, path));
    const own = read.filter((file) => file !== null);
    files = [...files.filter((file) => !own.some((newer) => sameFile(newer, file))), ...own];
    const attached = own.filter((file) => !file.pasted);
    // "line 90" right after a notebook or PDF is about that, not about an earlier file or a paste.
    sent = current = attached.length > 0 || read.includes(null) ? attached : own;
    elsewhere = 0;
  };
  // The lines the message names; the same for the main chat a side chat goes on from.
  const read = (message: MessageWithFiles): Map<TextFile, Range[]> | undefined => {
    if (message.role === "user") readFiles(message);
    if (files.length === 0) return;
    const text = textsOf(message.content).join("\n");
    if (message.role !== "user") {
      elsewhere = Math.max(elsewhere, longestCodeBlock(text));
      // The attached text of an edited file is the old one.
      const edited = editedFiles(message.content).map((path) => /^(.*[\\/])?(.*)$/.exec(path)!);
      const old = files.filter((file) => edited.some(([, folder = "", name]) => name === file.name && isAtPath(file, folder, name)));
      if (current.some((file) => old.includes(file))) current = [];
      files = files.filter((file) => !old.includes(file));
      return;
    }
    const count = text.trim().split("\n").length;
    if (count > 1) elsewhere = Math.max(elsewhere, count);
    // "line 91 of the same file" is about the file just named, and about one sent along with that question.
    const named = filesIn(placesOf(plainText(text), files));
    if (named.length > 0) current = sent.some((file) => named.includes(file)) ? named : [...sent, ...named];
    if (!/\p{Nd}/u.test(text)) return;
    const { wanted, leaves } = namedLines(text, files, current, elsewhere);
    if (leaves) current = [];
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
