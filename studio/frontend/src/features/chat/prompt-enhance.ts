// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  pinnedCheckpoint,
  servedCheckpoint,
} from "@/features/hub/lib/model-identity";
import { create } from "zustand";
import { persist } from "zustand/middleware";
import { syncAcrossWindows } from "../../lib/sync-across-windows.ts";
import { getInferenceStatus, streamChatCompletions } from "./api/chat-api";
import { isExternalModelId } from "./external-providers";
import { enhanceMaxTokens } from "./utils/enhance-max-tokens";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { buildShortRequest } from "./utils/chat-title";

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

/** External ids as is; a local one only while it is served. */
async function enhanceModel(
  signal: AbortSignal,
): Promise<{ model: string; windowSized: boolean }> {
  const { params, loadedModels, activeGgufVariant } =
    useChatRuntimeStore.getState();
  const picked = params.checkpoint;
  if (!picked) throw new PromptEnhanceError("Load a model first.");
  if (isExternalModelId(picked)) return { model: picked, windowSized: false };
  const served = servedCheckpoint(loadedModels, picked, activeGgufVariant);
  const status = await getInferenceStatus(signal, served || undefined);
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

/** One tool-free reply from the chat's model. `onText` gets the reply so far. */
export async function askChatModel(
  system: string,
  prompt: string,
  /** Characters the reply may need. */
  length: number,
  signal: AbortSignal,
  onText: (text: string) => void,
): Promise<string> {
  const { model, windowSized } = await enhanceModel(signal);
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

export function enhancePrompt(
  draft: string,
  instruction: string,
  signal: AbortSignal,
  onText: (text: string) => void,
): Promise<string> {
  return askChatModel(
    SYSTEM_PROMPT,
    `Instruction: ${instruction}\n\n<draft>\n${draft}\n</draft>`,
    draft.length,
    signal,
    onText,
  );
}

/** Small models sometimes echo the <draft> wrapper back. */
export function stripDraftTags(text: string): string {
  return text.replace(/^\s*<draft>\s*/i, "").replace(/\s*<\/draft>\s*$/i, "");
}
