// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { escapeRegExp } from "../../../lib/escape-regexp.ts";
import type { DepthPrompt, Lorebook, RoleplayMessageMeta, SceneSettings } from "../types";
import { DEFAULT_NOTE_DEPTH } from "./defaults.ts";
import { cleanReplyText, type ReplyCleanup } from "./display.ts";
import { activateLorebook, loreBudget, type ActivatedLore } from "./lorebook.ts";
import { applyMacros, applyNameMacros } from "./macros.ts";
import { seededRandom, shortName } from "./speakers.ts";

// One leading system message for prompt cache; strict templates reject later system turns.

export interface PromptCharacter {
  id: string;
  name: string;
  description: string;
  personality: string;
  scenario: string;
  mesExample: string;
  systemPrompt: string;
  postHistoryInstructions: string;
  depthPrompt: DepthPrompt | null;
  characterBook: Lorebook | null;
  assistant?: boolean;
  contextMessages?: number;
  replyLanguage?: string;
}

export interface HistoryEntry {
  role: "user" | "assistant";
  text: string;
  meta?: RoleplayMessageMeta | null;
}

export interface CharacterPromptOptions {
  examples?: "always" | "never";
  trimIncomplete?: boolean;
  collapseBlankLines?: boolean;
  loreScanDepth?: number;
  loreBudget?: number;
}

export interface BuildInput {
  cast: PromptCharacter[];
  speakerId: string;
  persona: { name: string; description: string };
  scene: SceneSettings;
  history: HistoryEntry[];
  now?: Date;
  /** Keeps system-block {{time}}/{{date}} fixed for the chat. */
  startedAt?: Date;
  /** Keeps system-block random macros stable across sends. */
  seed?: string;
  forUser?: boolean;
  options?: CharacterPromptOptions;
  model?: string;
}

export type PromptSource =
  | "builtIn"
  | "cardInstructions"
  | "card"
  | "assistantCard"
  | "lorebook"
  | "persona"
  | "chatScenario"
  | "cardScenario"
  | "examples";

export interface PromptSection {
  label: string;
  text: string;
  source: PromptSource;
}

export interface BuiltPrompt {
  system: string;
  texts: string[];
  sent: boolean[];
  noted: boolean[];
  stop: string[];
  speaker: PromptCharacter;
  lore: ActivatedLore;
  sections: PromptSection[];
  namesTurns: boolean;
  user: string;
  assistant: boolean;
}

export const SOLO_FRAME =
  "You are {{char}} in an ongoing roleplay with {{user}}. Write {{char}}'s next reply only. " +
  "Stay in character and keep the scene alive: react to what just happened, act, and bring in your own ideas, " +
  "feelings and small surprises instead of only asking {{user}} questions. " +
  "Leave {{user}}'s words, thoughts and actions to {{user}}.";

export const GROUP_FRAME =
  "This is a group roleplay between {{user}} and {{group}}. Each turn you are told which character speaks; " +
  "write only that character's next reply, in their own voice. Characters talk to each other as well as to {{user}}: " +
  "react to what was just said, tease, disagree, make plans and move the scene forward, rather than only asking {{user}} questions. " +
  "Leave {{user}}'s words, thoughts and actions to {{user}}.";

export const ASSISTANT_FRAME =
  "You are {{char}}, an AI assistant helping {{user}}. Follow the role and instructions below. " +
  "Be helpful, accurate and honest: say so when you are unsure, and ask a short question when a request is unclear. " +
  "Use Markdown where it makes an answer easier to read.";

export function cleanupFor(assistant: boolean, options: CharacterPromptOptions): CharacterPromptOptions {
  return assistant ? { ...options, trimIncomplete: false, collapseBlankLines: false } : options;
}

export function buildImpersonationMessages(input: Omit<BuildInput, "speakerId" | "forUser">): {
  system: string;
  messages: { role: "user" | "assistant"; content: string }[];
  stop: string[];
  user: string;
} {
  const cast = input.cast;
  const built = buildCharacterPrompt({ ...input, speakerId: cast[0]?.id ?? "", forUser: true });
  const user = built.user;
  const messages = input.history
    .map((entry, index) => ({ role: entry.role, content: built.texts[index] }))
    .filter((_message, index) => built.sent[index]);
  const last = messages[messages.length - 1];
  const ask =
    `[Write ${user}'s next message now: only what ${user} says and does, a few sentences in ${user}'s own voice ` +
    `and in the style ${user} has used so far. Do not narrate the world or write for any other character.]`;
  if (last?.role === "user") last.content = `${last.content}\n\n${ask}`.trim();
  else messages.push({ role: "user", content: ask });
  const stop = cast.map((member) => `\n${member.name}:`);
  return { system: built.system, messages, stop, user };
}

export function nudgeText(name: string): string {
  return `[Write the next reply only as ${name}.]`;
}

export function stripSpeakerPrefix(text: string, name: string): string {
  const full = name.trim();
  if (!full) return text;
  const names = [...new Set([full, shortName(full)])]
    .filter(Boolean)
    .sort((a, b) => b.length - a.length)
    .map(escapeRegExp)
    .join("|");
  const heading = new RegExp(`^\\s*#{1,6}[ \\t]*(?:\\*\\*)?(?:${names})(?:\\*\\*)?[ \\t]*:?[ \\t]*\\n+`, "i").exec(text);
  if (heading) return text.slice(heading[0].length);
  const label = new RegExp(`^\\s*(["“]?)(?:\\*\\*)?(?:${names})(?:\\*\\*)?\\s*:(?:\\*\\*)?\\s*`, "i").exec(text);
  if (!label) return text;
  const body = text.slice(label[0].length);
  // The quote belongs to the line unless the line opens its own.
  return label[1] && !/^["“]/.test(body) ? `${label[1]}${body}` : body;
}

export function replayedReply(text: string, name: string, group: boolean, recorded = name): string {
  // Strip the recorded name too, or renames replay as "Nova: Rin: Hello".
  const body = stripSpeakerPrefix(stripSpeakerPrefix(text, recorded), name).trim();
  return group ? `${name}: ${body}` : body;
}

/** Untrimmed so a resumed reply continues mid-word. */
export function resumedPrefill(partial: string, name: string, namesTurns: boolean): string {
  return namesTurns && partial ? `${name}: ${stripSpeakerPrefix(partial, name)}` : partial;
}

export function replyNameOf(
  meta: RoleplayMessageMeta | null | undefined,
  cast: readonly { id: string; name: string }[],
  fallback: string,
): string {
  if (meta?.kind !== "reply") return fallback;
  return cast.find((c) => c.id === meta.speakerId)?.name ?? meta.speakerName;
}

type ContentPart = { type: string; text?: string };

/** Tool replay relies on text/tool order, so only the first text is reformatted. */
export function shapeReplayMessage<M extends { role: string; content: unknown }>(
  message: M,
  text: string,
  replyName: string,
  group: boolean,
  recordedName = replyName,
  cleanup: ReplyCleanup = {},
): M {
  const parts = message.content as readonly ContentPart[];
  const firstText = parts.findIndex((part) => part.type === "text");
  if (message.role === "assistant" && parts.filter((part) => part.type === "text").length > 1) {
    const content = parts.map((part, index) => {
      if (part.type !== "text") return part;
      const text = cleanReplyText(part.text ?? "", cleanup);
      return { ...part, text: index === firstText ? replayedReply(text, replyName, group, recordedName) : text };
    });
    return { ...message, content };
  }
  const others = parts.filter((part) => part.type !== "text");
  const replacement = { type: "text", text };
  const content =
    firstText < 0 ? [replacement, ...others] : [...others.slice(0, firstText), replacement, ...others.slice(firstText)];
  return { ...message, content };
}

function exampleBlock(raw: string, expand: (value: string) => string): string {
  const blocks = expand(raw)
    .replace(/\r\n/g, "\n")
    .split(/<START>/i)
    .map((block) => block.trim())
    .filter(Boolean);
  return blocks.join("\n\n---\n\n");
}

function characterSection(character: PromptCharacter, expand: (value: string) => string): string {
  const parts: string[] = [];
  const description = expand(character.description).trim();
  if (description) parts.push(description);
  const personality = expand(character.personality).trim();
  if (personality) parts.push(`${character.name}'s personality: ${personality}`);
  return parts.join("\n\n");
}

const sameName = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();

const isHiddenTurn = (meta: RoleplayMessageMeta | null | undefined) => meta?.kind === "opening" || meta?.kind === "turn";

export function systemText(sections: readonly PromptSection[]): string {
  return sections
    .map((section, index) => (index === 0 ? section.text : `## ${section.label}\n${section.text}`))
    .join("\n\n");
}

type Expand = (value: string, options?: { char?: string; original?: string; turn?: boolean }) => string;

function castLore(
  cast: PromptCharacter[],
  history: HistoryEntry[],
  expand: Expand,
  options: CharacterPromptOptions,
): ActivatedLore {
  const recent = [...history]
    .reverse()
    .filter((entry) => !isHiddenTurn(entry.meta))
    .map((entry) => entry.text);
  const lore: ActivatedLore = { before: [], after: [], atDepth: [], fired: [] };
  // One budget for the whole cast, not one per member's book.
  const budget = loreBudget(cast.map((member) => member.characterBook), options.loreBudget);
  for (const member of cast) {
    const activated = activateLorebook(member.characterBook, recent, budget, {
      scanDepth: options.loreScanDepth,
      tokenBudget: options.loreBudget,
    });
    lore.before.push(...activated.before.map((t) => expand(t, { char: member.name })));
    lore.after.push(...activated.after.map((t) => expand(t, { char: member.name })));
    lore.atDepth.push(...activated.atDepth.map((d) => ({ ...d, content: expand(d.content, { char: member.name, turn: true }) })));
    lore.fired.push(...activated.fired);
  }
  return lore;
}

function systemSections(args: {
  cast: PromptCharacter[];
  speaker: PromptCharacter;
  group: boolean;
  persona: { name: string; description: string };
  personaName: string;
  user: string;
  steadyChar: string;
  scene: SceneSettings;
  lore: ActivatedLore;
  expand: Expand;
  examples: "always" | "never";
}): PromptSection[] {
  const { cast, speaker, group, user, steadyChar, lore, expand } = args;
  const sections: PromptSection[] = [];
  const language = !group && speaker.assistant ? speaker.replyLanguage?.trim() : "";
  const frame = group ? GROUP_FRAME : speaker.assistant ? ASSISTANT_FRAME : SOLO_FRAME;
  const defaultFrame = expand(language ? `${frame} Always reply in ${language}.` : frame);
  const override = speaker.systemPrompt.trim() && !group ? speaker.systemPrompt : "";
  sections.push({
    label: "Instructions",
    text: override ? expand(override, { original: defaultFrame }).trim() : defaultFrame,
    source: override ? "cardInstructions" : "builtIn",
  });
  if (lore.before.length) sections.push({ label: "Lore", text: lore.before.join("\n\n"), source: "lorebook" });
  for (const member of cast) {
    const body = characterSection(member, (value) => expand(value, { char: member.name }));
    if (body) sections.push({ label: member.name, text: body, source: member.assistant ? "assistantCard" : "card" });
  }
  if (lore.after.length) sections.push({ label: "More lore", text: lore.after.join("\n\n"), source: "lorebook" });
  const personaText = expand(args.persona.description, { char: steadyChar }).trim();
  if (personaText) {
    sections.push({ label: user === args.personaName ? `${user} (you)` : user, text: personaText, source: "persona" });
  }
  const sceneOverride = args.scene.scenario?.trim();
  const scenario = sceneOverride
    ? expand(sceneOverride, { char: steadyChar })
    : cast
        .map((member) => expand(member.scenario, { char: member.name }).trim())
        .filter(Boolean)
        .filter((value, index, all) => all.indexOf(value) === index)
        .join("\n\n");
  if (scenario) sections.push({ label: "Scenario", text: scenario, source: sceneOverride ? "chatScenario" : "cardScenario" });
  const examples = (args.examples === "never" ? [] : cast)
    .map((member) => {
      const block = exampleBlock(member.mesExample, (value) => expand(value, { char: member.name }));
      return block ? (group ? `${member.name}:\n${block}` : block) : "";
    })
    .filter(Boolean);
  if (examples.length) {
    sections.push({
      label: "Example dialogue",
      source: "examples",
      text: `These examples show how ${group ? "the characters speak" : `${speaker.name} speaks`}. They are not part of the story.\n\n${examples.join("\n\n")}`,
    });
  }
  return sections;
}

function renderHistory(args: {
  history: HistoryEntry[];
  cast: PromptCharacter[];
  speaker: PromptCharacter;
  spoken: Map<string, string>;
  steadyChar: string;
  personaName: string;
  user: string;
  namesTurns: boolean;
  options: CharacterPromptOptions;
}): string[][] {
  const { history, cast, speaker, spoken, steadyChar, user, namesTurns } = args;
  const nameOf = (id: string | undefined, fallback: string) =>
    cast.find((c) => c.id === id)?.name ?? (id ? spoken.get(id) : undefined) ?? fallback;
  // An untagged pre-cast reply keeps one author, not the current speaker.
  const nextReplyName = (index: number): string | null => {
    const next = history[index + 1];
    if (next?.role === "assistant" && next.meta?.kind === "reply") return nameOf(next.meta.speakerId, next.meta.speakerName);
    if (next?.role === "assistant") return steadyChar;
    return null;
  };
  return history.map((entry, index) => {
    const meta = entry.meta;
    const last = index === history.length - 1;
    if (meta?.kind === "turn") return [nudgeText(nameOf(meta.speakerId, speaker.name))];
    if (meta?.kind === "opening") return [entry.text.trim() || "[Start a new chat]"];
    if (entry.role === "assistant") {
      const name = replyNameOf(meta, cast, steadyChar);
      const text = cleanReplyText(entry.text, args.options);
      return [replayedReply(text, name, namesTurns, meta?.kind === "reply" ? meta.speakerName || name : name)];
    }
    // Name macros only: a fresh {{random}} or {{time}} would rewrite old turns.
    const text = applyNameMacros(entry.text, steadyChar, args.personaName).trim();
    const lines = [namesTurns ? `${user}: ${text}` : text];
    const answeredBy = !last && namesTurns ? nextReplyName(index) : null;
    if (answeredBy) lines.push(nudgeText(answeredBy));
    return lines;
  });
}

function injectDepthNotes(
  parts: string[][],
  history: HistoryEntry[],
  sent: boolean[],
  injections: { depth: number; text: string }[],
): boolean[] {
  const noted = history.map(() => false);
  for (const injection of injections) {
    const start = Math.max(0, history.length - 1 - Math.max(0, injection.depth));
    const fits = (index: number) => history[index]?.role === "user" && sent[index];
    let target = start;
    while (target > 0 && !fits(target)) target -= 1;
    if (!fits(target)) for (target = start; target < history.length && !fits(target); ) target += 1;
    if (!fits(target)) continue;
    const text = injection.text.trim();
    parts[target].push(text.startsWith("[") ? text : `[${text}]`);
    noted[target] = true;
  }
  return noted;
}

/** Strict templates need a user turn first. */
function limitContext(history: HistoryEntry[], sent: boolean[], count: number): void {
  let kept = 0;
  let first = history.length;
  for (let index = history.length - 1; index >= 0 && kept < count; index -= 1) {
    if (!sent[index]) continue;
    kept += 1;
    first = index;
  }
  if (kept < count) return;
  while (first < history.length && (!sent[first] || history[first].role !== "user")) first += 1;
  if (first === history.length) {
    first = -1;
    for (let index = history.length - 1; index >= 0 && first < 0; index -= 1) {
      if (sent[index] && history[index].role === "user") first = index;
    }
  }
  for (let index = 0; index < first; index += 1) sent[index] = false;
}

export function buildCharacterPrompt(input: BuildInput): BuiltPrompt {
  const now = input.now ?? new Date();
  const systemNow = input.startedAt ?? now;
  const cast = input.cast;
  const speaker = cast.find((c) => c.id === input.speakerId) ?? cast[0];
  if (!speaker) throw new Error("A character chat needs at least one character.");
  const group = cast.length > 1;
  const names = cast.map((c) => c.name);
  const history = input.history;
  const personaName = input.persona.name || "User";
  const spoken = new Map<string, string>();
  for (const entry of history) if (entry.meta?.kind === "reply") spoken.set(entry.meta.speakerId, entry.meta.speakerName);
  // A persona sharing a character's name would read as that character.
  const user = [...names, ...spoken.values()].some((name) => sameName(name, personaName)) ? `${personaName} (you)` : personaName;
  // In a group, following the speaker would change the system block every turn.
  const steadyChar = group ? cast[0].name : speaker.name;
  const seed = input.seed ?? "";
  const expand: Expand = (value, options = {}) =>
    applyMacros(value, {
      char: options.char ?? speaker.name,
      user,
      now: options.turn ? now : systemNow,
      group: names,
      original: options.original,
      random: seededRandom(`${seed}\u0001${options.turn ? history.length : "system"}\u0001${value}`),
      model: input.model,
    });

  const assistant = !group && Boolean(speaker.assistant);
  const options = cleanupFor(assistant, input.options ?? {});
  const lore = castLore(cast, history, expand, options);
  const sections = systemSections({
    cast, speaker, group, persona: input.persona, personaName, user, steadyChar, scene: input.scene, lore, expand,
    examples: options.examples ?? "always",
  });
  const system = systemText(sections);

  // Strict templates reject consecutive user turns, so drop unanswered hidden turns.
  const sent = history.map((entry, index) => !isHiddenTurn(entry.meta) || history[index + 1]?.role !== "user");
  if (assistant && speaker.contextMessages) limitContext(history, sent, speaker.contextMessages);
  const namesTurns =
    group || history.some((entry) => entry.meta?.kind === "turn") || [...spoken.keys()].some((id) => id !== speaker.id);
  const parts = renderHistory({ history, cast, speaker, spoken, steadyChar, personaName, user, namesTurns, options });

  const injections: { depth: number; text: string }[] = [];
  const note = input.scene.authorsNote;
  if (note?.text?.trim()) injections.push({ depth: note.depth ?? DEFAULT_NOTE_DEPTH, text: expand(note.text, { turn: true }) });
  if (speaker.depthPrompt?.prompt.trim()) {
    injections.push({ depth: speaker.depthPrompt.depth, text: expand(speaker.depthPrompt.prompt, { turn: true }) });
  }
  injections.push(...lore.atDepth.map((entry) => ({ depth: entry.depth, text: entry.content })));
  const noted = injectDepthNotes(parts, history, sent, injections);

  if (history.length && history[history.length - 1].role === "user") {
    const lastParts = parts[history.length - 1];
    const post = speaker.postHistoryInstructions.trim();
    if (post && !input.forUser) lastParts.push(expand(post, { original: "", turn: true }));
    if (history[history.length - 1].meta?.kind === "turn") {
      const nudge = lastParts.shift();
      if (nudge && !input.forUser) lastParts.push(nudge);
    } else if (namesTurns && !input.forUser) {
      lastParts.push(nudgeText(speaker.name));
    }
  }
  const texts = parts.map((lines) => lines.filter(Boolean).join("\n\n"));

  const stop = assistant && !namesTurns ? [] : [`\n${user}:`];
  if (namesTurns) {
    const others = new Set([...names, ...spoken.values()]);
    others.delete(speaker.name);
    for (const name of others) stop.push(`\n${name}:`);
  }

  return { system, texts, sent, noted, stop, speaker, lore, sections, namesTurns, user, assistant };
}
