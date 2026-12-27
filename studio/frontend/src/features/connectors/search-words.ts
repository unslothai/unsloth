// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

/** What people call these when their own text does not say it. */
const ALSO: Record<string, string> = {
  playwright: "search browser browse web internet online click form screenshot shopping booking",
  files: "documents desktop downloads disk pdf organize tidy rename",
  "unsloth-docs": "training fine-tuning finetune help guide",
  context7: "code coding programming framework api documentation",
  "chrome-devtools": "browser web website debug performance speed console",
  git: "code coding repository commits version branch",
  blender: "model animation rendering",
  roblox: "game",
  unreal: "game engine 3d",
  unity: "game engine 3d",
  godot: "game engine",
  figma: "design ui mockup",
  gmail: "email inbox messages",
  "google-calendar": "schedule meetings appointments",
  "google-drive": "documents cloud storage",
  slack: "chat messages team",
  discord: "chat community",
  telegram: "chat phone",
  notion: "notes wiki documents",
  hubspot: "crm customers sales",
  zapier: "automation",
  github: "git repository coding",
  huggingface: "ai training hub",
  canva: "images graphics slides",
  dropbox: "cloud storage documents",
  atlassian: "tickets wiki",
  linear: "tickets tasks bugs",
  monday: "project tasks planning",
  clickup: "project planning",
  airtable: "spreadsheet table database",
  stripe: "money billing",
  sentry: "crash bugs",
  supabase: "sql postgres",
};

export const alsoCalled = (id: string): string => ALSO[id] ?? "";

export const UNSLOTH_APP = {
  label: "Unsloth (this app)",
  description: "Ask it to load models, make images, train and export.",
};
export const UNSLOTH_TEXT = `${UNSLOTH_APP.label} ${UNSLOTH_APP.description}`.toLowerCase();

const FILLER = new Set((
  "a an and are as at be by can could do does for from give have help how i im in into is it its let like make me my need of on or our "
  + "please so some something that the then this to up us use using via want we what when which with would you your "
  + "able access ai app apps assistant connect get mcp model open read see server servers tool tools unsloth work"
).split(" "));

const plain = (text: string) => ` ${text.toLowerCase().replace(/['’]/g, "").replace(/[^\p{L}\p{N}]+/gu, " ").trim()} `;

/** The words of a query that say something, or all of them when none does. */
export function tellingWords(query: string): string[] {
  const typed = plain(query).trim().split(" ").filter(Boolean);
  const told = typed.filter((word) => !FILLER.has(word));
  return (told.length ? told : typed).map((word) => (word.length > 3 ? word.replace(/s$/, "") : word));
}

/** Matches a few words as a search, and a sentence by the words in it that say something. */
export function wordMatcher(query: string, texts: readonly string[]): { matches: (text: string) => boolean; loose: boolean } {
  const words = tellingWords(query);
  const every = (text: string) => words.every((word) => text.toLowerCase().includes(word));
  if (words.length < 2 || texts.some(every)) return { matches: every, loose: false };
  return { matches: (text) => words.some((word) => plain(text).includes(` ${word}`)), loose: true };
}
