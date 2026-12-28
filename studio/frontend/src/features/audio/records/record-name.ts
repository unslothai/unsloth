// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


const TAGS = /\[[^\]\n]{1,40}\]|<[^>\n]{1,40}>/g;
const SPEAKER = /^\s*(?:speaker\s*\d+|[\p{Lu}][\p{L}'’-]{0,20})\s*:\s+/iu;
const CLAUSE = /[.!?…;:]+["”’')\]]*(?=\s|$)|\s[—–-]\s|\n/u;
const MOST_WORDS = 6;

const firstLine = (text: string) =>
  text
    .split("\n")
    .map((line) => line.replace(TAGS, " ").replace(SPEAKER, "").trim())
    .find((line) => /[\p{L}\p{N}]/u.test(line)) ?? "";

const chorusLine = (text: string) => {
  const chorus = /\[\s*chorus[^\]]*\]/i.exec(text);
  return chorus ? firstLine(text.slice(chorus.index + chorus[0].length)) : "";
};

export function clipTitle(
  text: string,
  song = false,
  most = MOST_WORDS,
): string {
  const line = (song && chorusLine(text)) || firstLine(text);
  if (!line) return "";
  const end = CLAUSE.exec(line);
  const clause = (
    end && end.index > 1 ? line.slice(0, end.index) : line
  ).trim();
  const comma = clause.indexOf(",");
  const words = clause.split(/\s+/);
  if (words.length <= most) return tidy(clause);
  const upTo = comma > 0 ? clause.slice(0, comma).split(/\s+/) : words;
  if (upTo.length >= 2 && upTo.length <= most)
    return tidy(upTo.join(" "));
  return `${tidy(words.slice(0, most - 1).join(" "))}…`;
}

function tidy(text: string): string {
  const bare = text.replace(/^["“‘'(]+|[\s,;:"”)]+$/gu, "").trim();
  return bare.charAt(0).toLocaleUpperCase() + bare.slice(1);
}

const SECTIONS =
  /\[\s*(?:intro|verse|pre-?chorus|chorus|refrain|hook|bridge|drop|break|solo|inst(?:rumental)?|outro|end)\b[^\]\n]*\]/i;
export const isLyrics = (text: string) => SECTIONS.test(text);

const oneLine = (text: string) => text.trim().split(/\s+/).join(" ");

/** What a song was made from. Its prompt is the description, or without one the start of its lyrics on one line. */
export function songRecipe(clip: {
  prompt: string;
  settings?: Record<string, unknown> | null;
}): { lyrics: string; about: string; durationS: number | null } {
  const { lyrics: kept, duration_s: length } = clip.settings ?? {};
  const lyrics =
    typeof kept === "string" && kept.trim()
      ? kept.trim()
      : isLyrics(clip.prompt)
        ? clip.prompt
        : "";
  return {
    lyrics,
    about:
      lyrics && oneLine(lyrics).startsWith(oneLine(clip.prompt))
        ? ""
        : clip.prompt,
    durationS: typeof length === "number" ? length : null,
  };
}

export interface LyricLine {
  text: string;
  section: string | null;
}

export function lyricLines(text: string): LyricLine[] {
  const lines: LyricLine[] = [];
  let section: string | null = null;
  for (const raw of text.split("\n")) {
    const tag = /^\s*\[([^\]\n]+)\]\s*$/.exec(raw);
    if (tag) {
      section = tag[1].trim();
      section =
        section.charAt(0).toUpperCase() + section.slice(1).toLowerCase();
      continue;
    }
    const line = raw.replace(TAGS, " ").trim();
    if (!line) continue;
    lines.push({ text: line, section });
    section = null;
  }
  return lines;
}

export function nameOfSource(
  source: { kind: string; name: string } | null,
): string {
  if (!source) return "";
  return source.kind === "clip"
    ? clipTitle(source.name, isLyrics(source.name)) || source.name
    : source.name.replace(/\.[a-z0-9]{2,4}$/i, "");
}
