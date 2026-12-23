// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import type { CharacterPatch } from "./api";
import type { AssistantSettings, Character, CharacterDraft, CharacterVoice } from "./types";

// Mirrors the server's limits (cards.py), so the editor refuses what the save would reject.
export const MAX_TAGS = 64;
export const MAX_TAG_CHARS = 100;
export const MAX_ALTERNATE_GREETINGS = 64;
// cards.MAX_FIELD_CHARS: the server rejects a longer field instead of clipping it.
export const MAX_FIELD_CHARS = 200_000;
export const MAX_ASSISTANT_STARTERS = 8;
export const MAX_STARTER_CHARS = 500;
export const MAX_CONTEXT_MESSAGES = 200;

/** Clipped to the server's cap without leaving half a surrogate pair at the cut. */
export function clipField(text: string): string {
  if (text.length <= MAX_FIELD_CHARS) return text;
  const end = /[\uD800-\uDBFF]/.test(text[MAX_FIELD_CHARS - 1]) ? MAX_FIELD_CHARS - 1 : MAX_FIELD_CHARS;
  return text.slice(0, end);
}

export function blankDraft(kind: "character" | "assistant" = "character"): CharacterDraft {
  return {
    name: "",
    description: "",
    personality: "",
    scenario: "",
    firstMes: "",
    alternateGreetings: [],
    mesExample: "",
    systemPrompt: "",
    postHistoryInstructions: "",
    creatorNotes: "",
    creator: "",
    characterVersion: "",
    tags: [],
    talkativeness: 0.5,
    favorite: false,
    depthPrompt: null,
    characterBook: null,
    voice: null,
    assistant: kind === "assistant" ? { emoji: "", starters: [] } : null,
    model: null,
  };
}

export function draftOf(character: Character): CharacterDraft {
  const { name, description, personality, scenario, firstMes, alternateGreetings, mesExample, systemPrompt,
    postHistoryInstructions, creatorNotes, creator, characterVersion, tags, talkativeness, favorite, depthPrompt,
    characterBook } = character;
  return {
    name, description, personality, scenario, firstMes, alternateGreetings: [...alternateGreetings], mesExample,
    systemPrompt, postHistoryInstructions, creatorNotes, creator, characterVersion, tags: [...tags], talkativeness,
    favorite, depthPrompt, characterBook, voice: character.voice ? { ...character.voice } : null,
    assistant: character.assistant ? { ...character.assistant, starters: [...character.assistant.starters] } : null,
    model: character.model?.id ? { ...character.model } : null,
  };
}

/** Adds comma-separated tags, skipping ones already there in any letter case. */
export function addTags(tags: string[], raw: string): string[] {
  const seen = new Set(tags.map((tag) => tag.toLowerCase()));
  const next = [...tags];
  for (const part of raw.split(",")) {
    const tag = part.trim().slice(0, MAX_TAG_CHARS);
    if (!tag || seen.has(tag.toLowerCase())) continue;
    seen.add(tag.toLowerCase());
    next.push(tag);
  }
  return next.length === tags.length ? tags : next.slice(0, MAX_TAGS);
}

/** The text sent with every turn, for the editor's token estimate. */
export function permanentPromptText(draft: CharacterDraft): string {
  return [
    draft.description,
    draft.personality,
    draft.scenario,
    draft.mesExample,
    draft.systemPrompt,
    draft.postHistoryInstructions,
    draft.depthPrompt?.prompt ?? "",
    // Always-on lore rides every turn too; keyword entries only when they fire.
    ...(draft.characterBook?.entries ?? [])
      .filter((entry) => entry.constant && entry.enabled !== false)
      .map((entry) => entry.content ?? ""),
  ]
    .map((field) => field.trim())
    .filter(Boolean)
    .join("\n");
}

/** The create/update body; an empty note or book is cleared rather than saved empty. */
export function toSavePayload(draft: CharacterDraft): {
  fields: CharacterPatch & { name: string };
  clear: NonNullable<CharacterPatch["clear"]>;
} {
  const { depthPrompt, characterBook, voice, assistant, model, ...rest } = draft;
  const keepNote = Boolean(depthPrompt?.prompt.trim());
  const keepBook = Boolean(characterBook?.entries.length);
  const keepVoice = hasVoice(voice);
  return {
    fields: {
      ...rest,
      name: draft.name.trim(),
      alternateGreetings: draft.alternateGreetings.filter((g) => g.trim()),
      ...(keepNote ? { depthPrompt } : {}),
      ...(keepBook ? { characterBook } : {}),
      ...(keepVoice ? { voice } : {}),
      ...(assistant ? { assistant: cleanAssistant(assistant) } : {}),
      ...(model?.id ? { model } : {}),
    },
    clear: [
      ...(keepNote ? [] : (["depthPrompt"] as const)),
      ...(keepBook ? [] : (["characterBook"] as const)),
      ...(keepVoice ? [] : (["voice"] as const)),
      ...(assistant ? [] : (["assistant"] as const)),
      ...(model?.id ? [] : (["model"] as const)),
    ],
  };
}

export function isAssistant(character: { assistant?: AssistantSettings | null }): boolean {
  return Boolean(character.assistant);
}

export function cleanAssistant(assistant: AssistantSettings): AssistantSettings {
  const { temperature, topP, webSearch, codeTools, knowledgeBaseId, contextMessages, replyLanguage } = assistant;
  const { mcpTools, thinking, thinkingEffort } = assistant;
  const { topK, minP, repetitionPenalty, presencePenalty, webFetch, deepResearch } = assistant;
  const language = replyLanguage?.trim();
  const model = assistant.preferredModel?.trim();
  return {
    emoji: assistant.emoji.trim(),
    starters: assistant.starters.map((s) => s.trim()).filter(Boolean).slice(0, MAX_ASSISTANT_STARTERS),
    ...(temperature === undefined ? {} : { temperature }),
    ...(topP === undefined ? {} : { topP }),
    ...(topK === undefined ? {} : { topK: clampNumber(Math.round(topK), -1, 100) }),
    ...(minP === undefined ? {} : { minP }),
    ...(repetitionPenalty === undefined ? {} : { repetitionPenalty }),
    ...(presencePenalty === undefined ? {} : { presencePenalty }),
    ...(webSearch ? { webSearch } : {}),
    ...(webFetch ? { webFetch } : {}),
    ...(deepResearch ? { deepResearch } : {}),
    ...(codeTools ? { codeTools } : {}),
    ...(knowledgeBaseId ? { knowledgeBaseId } : {}),
    ...(contextMessages === undefined ? {} : { contextMessages: clampNumber(contextMessages, 1, MAX_CONTEXT_MESSAGES) }),
    ...(language ? { replyLanguage: language } : {}),
    ...(mcpTools ? { mcpTools } : {}),
    ...(mcpTools && assistant.mcpServers ? { mcpServers: assistant.mcpServers.slice(0, 64) } : {}),
    ...(thinking === undefined ? {} : { thinking }),
    ...(thinking !== false && thinkingEffort ? { thinkingEffort } : {}),
    ...(model ? { preferredModel: model } : {}),
  };
}

/** Whether a voice sets anything, so an all-default one is cleared instead of saved. */
export function hasVoice(voice: CharacterVoice | null | undefined): voice is CharacterVoice {
  return Boolean(
    voice &&
      (voice.engine || voice.studioModel || voice.studioVoiceId || voice.systemVoiceURI || voice.providerVoice?.trim() || voice.providerId || voice.providerModel?.trim() || voice.providerInstructions?.trim() || voice.rate !== undefined || voice.pitch !== undefined),
  );
}

/** Rounds into [min, max]; anything unparsable becomes `fallback`. */
export function clampNumber(value: number, min = -Infinity, max = Infinity, fallback = Number.isFinite(min) ? min : 0): number {
  if (!Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, Math.round(value)));
}
