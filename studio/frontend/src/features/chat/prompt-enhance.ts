// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ownAnsweringModel } from "@/features/characters/answering-model";
import { resolveCharacterTurn } from "@/features/characters/chat-runtime";
import {
  restoreDisplacedChatModel,
  speakerModelRun,
} from "@/features/characters/speaker-model-run";
import {
  pinnedCheckpoint,
  servedCheckpoint,
} from "@/features/hub/lib/model-identity";
import { getLocale, translate } from "@/i18n";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../lib/sync-across-windows.ts";
import { getInferenceStatus, streamChatCompletions } from "./api/chat-api";
import { isExternalModelId } from "./external-providers";
import { enhanceMaxTokens } from "./utils/enhance-max-tokens";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { buildShortRequest } from "./utils/chat-title";
import { type DraftPart, isTypedPart } from "./utils/pasted-text";

export type PromptEnhanceOption = {
  id: string;
  name: string;
  hint: string;
  instruction: string;
  pinned?: boolean;
};

export const BUILT_IN_ENHANCE_OPTIONS: readonly PromptEnhanceOption[] = [
  {
    id: "improve",
    name: "Improve",
    hint: "Spelling, punctuation and broken phrasing",
    instruction:
      "Fix spelling, grammar, punctuation, and broken phrasing. Preserve the tone and approximate length. Don’t add requests or details.",
  },
  {
    id: "rephrase",
    name: "Rephrase",
    hint: "Clarify your goal, intent and key details",
    instruction:
      "Rewrite for clarity and structure. Put the goal first, then organize the details, constraints, and expected output stated or implied in the draft. Preserve every requirement. Don’t invent facts or add requirements.",
  },
  {
    id: "shorten",
    name: "Shorten",
    hint: "Slightly shorter, same meaning",
    instruction:
      "Make the prompt slightly shorter by cutting filler, repetition, and needless qualifiers. Preserve its meaning, tone, language, every request and constraint, and all meaningful details.",
  },
];

export const PROMPT_ENHANCE_STORAGE_KEY = "unsloth_prompt_enhance_options";

type PromptEnhanceOptionsState = {
  custom: PromptEnhanceOption[];
  save: (
    option: Omit<PromptEnhanceOption, "id" | "hint"> & { id?: string },
  ) => void;
  remove: (id: string) => void;
  togglePin: (id: string) => void;
  restore: (option: PromptEnhanceOption, index: number) => void;
};

export function orderEnhanceOptions(
  options: readonly PromptEnhanceOption[],
): PromptEnhanceOption[] {
  return [
    ...options.filter((o) => o.pinned),
    ...options.filter((o) => !o.pinned),
  ];
}

export function defaultOptionName(instruction: string): string {
  const words = instruction.trim().split(/\s+/).filter(Boolean);
  const head = words.slice(0, 5).join(" ");
  const name = head.length > 40 ? `${head.slice(0, 40).trimEnd()}...` : head;
  return words.length > 5 && name === head ? `${name}...` : name;
}

function newId(): string {
  return typeof globalThis.crypto?.randomUUID === "function"
    ? globalThis.crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

export const usePromptEnhanceOptions = create<PromptEnhanceOptionsState>()(
  persist(
    (set) => ({
      custom: [],
      save: ({ id, name, instruction }) =>
        set((state) => {
          const previous = id
            ? state.custom.find((o) => o.id === id)
            : undefined;
          const option = {
            id: id ?? newId(),
            pinned: previous?.pinned ?? false,
            name: name.trim() || defaultOptionName(instruction),
            hint: instruction.trim(),
            instruction: instruction.trim(),
          };
          return {
            custom: id
              ? state.custom.map((o) => (o.id === id ? option : o))
              : [...state.custom, option],
          };
        }),
      remove: (id) =>
        set((state) => ({ custom: state.custom.filter((o) => o.id !== id) })),
      togglePin: (id) =>
        set((state) => ({
          custom: state.custom.map((o) =>
            o.id === id ? { ...o, pinned: !o.pinned } : o,
          ),
        })),
      restore: (option, index) =>
        set((state) => {
          if (state.custom.some((o) => o.id === option.id)) return state;
          const custom = [...state.custom];
          custom.splice(Math.min(index, custom.length), 0, option);
          return { custom };
        }),
    }),
    { name: PROMPT_ENHANCE_STORAGE_KEY, version: 1 },
  ),
);

syncAcrossWindows(usePromptEnhanceOptions);

export const usePromptEnhanceRun = create<{ running: boolean }>(() => ({
  running: false,
}));

export class PromptEnhanceError extends Error {}

/** The model that answers this chat: external ids as is; a local one only while it is served. */
async function enhanceModel(
  signal: AbortSignal,
  threadId?: string | null,
): Promise<{ model: string; windowSized: boolean }> {
  const chat = useChatRuntimeStore.getState();
  const turn = await resolveCharacterTurn({
    threadId: (threadId === undefined ? chat.activeThreadId : threadId) ?? undefined,
    messages: [],
  });
  const solo = turn?.cast.length === 1 ? turn : null;
  const own = solo && ownAnsweringModel(solo.cast[0], chat);
  const speaking =
    solo &&
    (await speakerModelRun(solo, chat, signal, chat.reasoningEnabled, false));
  if (!speaking) {
    const { checkpoint } = chat.params;
    await restoreDisplacedChatModel(
      checkpoint,
      isExternalModelId(checkpoint) ? null : (chat.activeGgufVariant ?? null),
      signal,
    );
  }
  const { params, loadedModels, activeGgufVariant } =
    speaking?.runtime ?? chat;
  const picked = params.checkpoint;
  if (!picked) throw new PromptEnhanceError("Load a model first.");
  if (isExternalModelId(picked)) {
    // A reply may fall back from a local model to a connection; a draft or a diff must not.
    if (solo && own && !isExternalModelId(own.id)) {
      throw new PromptEnhanceError(
        translate(
          "characters.speakerModel.fallbackTitle",
          { name: solo.cast[0].name },
          getLocale(),
        ),
      );
    }
    return { model: picked, windowSized: false };
  }
  const served =
    speaking?.served ??
    servedCheckpoint(loadedModels, picked, activeGgufVariant);
  const status = speaking?.status ?? await getInferenceStatus(signal, served || undefined);
  if (!status.active_model || status.is_audio || status.is_diffusion) {
    throw new PromptEnhanceError("Load a chat model first.");
  }
  const pinned = pinnedCheckpoint(served, activeGgufVariant);
  return {
    model: pinned !== picked ? pinned : status.active_model,
    // llama-server sizes an unset max_tokens to the window; text-diffusion falls back to 256.
    windowSized: Boolean(status.is_gguf),
  };
}

const SYSTEM_PROMPT = [
  "You edit a draft message that the user is about to send to an AI assistant.",
  "Do not answer, carry out or comment on the request in the draft: only rewrite the draft itself.",
  "Write in the draft's language unless the instruction says otherwise.",
  "Reply with the rewritten draft only, with no preamble, explanation or surrounding quotes.",
].join(" ");

function deltaText(content: unknown): string {
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return "";
  return content
    .map((part) =>
      part &&
      typeof part === "object" &&
      (part as { type?: unknown }).type === "text"
        ? String((part as { text?: unknown }).text ?? "")
        : typeof part === "string"
          ? part
          : "",
    )
    .join("");
}

/** Drops a reasoning block that opens the reply; an unclosed one hides everything so far. */
export function visibleRewrite(raw: string): string {
  const text = raw.trimStart();
  if (!/^<think>/i.test(text)) return text;
  const close = text.search(/<\/think>/i);
  return close < 0 ? "" : text.slice(close + "</think>".length).trimStart();
}

export async function askChatModel(
  system: string,
  prompt: string,
  length: number,
  signal: AbortSignal,
  onText: (text: string) => void,
  threadId?: string | null,
): Promise<string> {
  const { model, windowSized } = await enhanceModel(signal, threadId);
  const base = await buildShortRequest(model, "", system);
  if (!base)
    throw new PromptEnhanceError("This model is not available right now.");
  let raw = "";
  let finishReason: string | null = null;
  const stream = streamChatCompletions(
    {
      ...base,
      max_tokens: enhanceMaxTokens(windowSized, base.max_tokens, length),
      messages: [
        { role: "system", content: system },
        { role: "user", content: prompt },
      ],
    },
    signal,
  );
  for await (const event of stream) {
    const choice = event.choices?.[0];
    finishReason = choice?.finish_reason ?? finishReason;
    const delta = deltaText(choice?.delta?.content);
    if (!delta) continue;
    raw += delta;
    const shown = stripDraftTags(visibleRewrite(raw));
    if (shown.trim()) onText(shown);
  }
  const result = stripDraftTags(visibleRewrite(raw)).trim();
  if (!result) throw new PromptEnhanceError("The model returned nothing.");
  if (finishReason === "length") {
    throw new PromptEnhanceError("The rewrite was cut off before it finished.");
  }
  return result;
}

const ATTACHED_NOTE =
  "The draft is a request about a text that stays attached. Rewrite the request, in the language it is written in. Do not write what it asks for.";
const PLACEHOLDER_NOTE =
  "[pasted text 1] and the like in the draft stand for texts the user pasted there. Keep each in its place. Rewrite only the words around them, in the language they are written in, and do not write what they ask for.";

export function enhancePrompt(
  draft: string,
  instruction: string,
  signal: AbortSignal,
  onText: (text: string) => void,
  {
    system = SYSTEM_PROMPT,
    note = "",
    threadId,
  }: { system?: string; note?: string; threadId?: string | null } = {},
): Promise<string> {
  return askChatModel(
    system,
    `${note}Instruction: ${instruction}\n\n<draft>\n${draft}\n</draft>`,
    draft.length,
    signal,
    onText,
    threadId,
  );
}

export async function enhanceTyped(
  parts: readonly DraftPart[],
  instruction: string,
  signal: AbortSignal,
  onText: (text: string) => void,
  threadId?: string | null,
): Promise<string> {
  const typed = parts.filter(isTypedPart);
  const pastes = parts.filter((part) => part.pasted);
  if (typed.length === 1 && parts.every((part) => part.pasted || part === typed[0] || !part.text.trim())) {
    const own = typed[0].text.trim();
    const inPlace = (rewrite: string) =>
      parts.map((part) => (part === typed[0] ? part.text.replace(own, () => rewrite) : part.text)).join("");
    return inPlace(
      await enhancePrompt(own, instruction, signal, (text) => onText(inPlace(text)), {
        system: `${SYSTEM_PROMPT} ${ATTACHED_NOTE}`,
        threadId,
      }),
    );
  }
  // An earlier rewrite may have left such names in the typed text.
  const taken = typed.flatMap(({ text }) => [...text.matchAll(/\[pasted text (\d+)\]/g)].map((match) => Number(match[1])));
  const first = Math.max(0, ...taken) + 1;
  const placeholders = pastes.map((_, index) => `[pasted text ${first + index}]`);
  const draft = parts.map((part) => (part.pasted ? placeholders[pastes.indexOf(part)] : part.text)).join("");
  // A paste that began its line does so again: text or an indent before it would shift only its first line.
  const fill = (text: string) =>
    text.replace(/([^\S\n]*)(\[pasted text \d+\])/g, (found, space, name, at) => {
      const paste = pastes[placeholders.indexOf(name)];
      if (!paste) return found;
      const indent = /(?:^|\n)([^\S\n]*)$/.exec(draft.slice(0, draft.indexOf(name)))?.[1];
      if (indent === undefined) return space + paste.text;
      return (at === 0 || text[at - 1] === "\n" ? "" : "\n") + indent + paste.text;
    });
  const rewrite = await enhancePrompt(draft, instruction, signal, (text) => onText(fill(text)), {
    note: `${PLACEHOLDER_NOTE}\n\n`,
    threadId,
  });
  const endsLine = (text: string, placeholder: string) => /^[^\S\n]*(\n|$)/.test(text.slice(text.indexOf(placeholder) + placeholder.length));
  const kept = (rewrite.match(/\[pasted text \d+\]/g) ?? []).filter((name) => placeholders.includes(name));
  return kept.join() === placeholders.join() &&
    placeholders.every((placeholder) => endsLine(rewrite, placeholder) || !endsLine(draft, placeholder))
    ? fill(rewrite)
    : [rewrite, ...pastes.map(({ text }, index) => `${placeholders[index]}\n${text}`)].join("\n\n");
}

/** Small models sometimes echo the <draft> wrapper back. */
export function stripDraftTags(text: string): string {
  return text.replace(/^\s*<draft>\s*/i, "").replace(/\s*<\/draft>\s*$/i, "");
}
