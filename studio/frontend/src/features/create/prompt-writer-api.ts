// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  getInferenceStatus,
  streamChatCompletions,
} from "@/features/chat/api/chat-api";
import {
  type ExternalProviderConfig,
  buildExternalModelId,
  isDecisionConnection,
  providerModelSupportsVision,
} from "@/features/chat/external-providers";
import { visibleRewrite } from "@/features/chat/prompt-enhance";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { buildShortRequest } from "@/features/chat/utils/chat-title";

export interface PromptWriter {
  id: string;
  name: string;
  /** Where it runs, when that is not this computer. */
  provider: string | null;
  /** Whether it can look at a picture. */
  sees: boolean;
}

/** A picture to describe, or a few words to fill out. */
export type PromptSource = { picture: string } | { words: string };

const MEDIUM = {
  image: {
    maker: "an image generator",
    cover:
      "Cover the subject, setting, composition, lighting, colours and the medium or style",
  },
  video: {
    maker: "a video generator",
    cover:
      "Cover the subject, setting, how things move, the camera's movement, lighting and style",
  },
} as const;
export type PromptMedium = keyof typeof MEDIUM;

const MAX_TOKENS = 1024;

function systemPrompt(source: PromptSource, medium: PromptMedium): string {
  const { maker, cover } = MEDIUM[medium];
  return [
    `You write prompts for ${maker}.`,
    ...("picture" in source
      ? [
          medium === "video"
            ? "Look at the picture and write one prompt for a short clip that opens on it."
            : "Look at the picture and write one prompt that would recreate it.",
          `${cover}, and quote any readable text.`,
        ]
      : [
          "The user has written a rough prompt. Fill it out into one complete prompt for the same thing.",
          `${cover}, wherever the rough prompt leaves them open.`,
          "Keep every detail and any quoted text it already has, and write in its language.",
        ]),
    "Write one plain paragraph of 40 to 120 words, starting with the subject.",
    "Reply with the prompt only.",
  ].join(" ");
}

function connectedWriters(
  providers: readonly ExternalProviderConfig[],
): PromptWriter[] {
  const rows = providers
    .filter((p) => !isDecisionConnection(p))
    .flatMap((p) =>
      p.models.map((model) => {
        const vision = providerModelSupportsVision(p.providerType, model);
        return {
          rank: vision === true ? 0 : vision === null ? 1 : 2,
          id: buildExternalModelId(p.id, model),
          name: model,
          provider: p.name,
          // null: a server of your own does not say.
          sees: vision !== false,
        };
      }),
    );
  return rows
    .sort((a, b) => a.rank - b.rank)
    .map(({ rank: _, ...writer }) => writer);
}

export async function listPromptWriters(
  signal?: AbortSignal,
): Promise<PromptWriter[]> {
  const { providers, connectionsEnabled } =
    useExternalProvidersStore.getState();
  const connected = connectionsEnabled ? connectedWriters(providers) : [];
  const status = await getInferenceStatus(signal).catch(() => null);
  const id = status?.active_model;
  if (!id || status.is_audio || status.is_diffusion) return connected;
  return [
    {
      id,
      name: id.split("/").pop() ?? id,
      provider: null,
      sees: Boolean(status.is_vision),
    },
    ...connected,
  ];
}

export async function writePrompt(
  model: string,
  source: PromptSource,
  medium: PromptMedium,
  signal: AbortSignal,
  onText: (text: string) => void,
): Promise<string> {
  const system = systemPrompt(source, medium);
  const base = await buildShortRequest(model, "", system);
  if (!base) throw new Error("This model is not available right now.");
  let raw = "";
  const stream = streamChatCompletions(
    {
      ...base,
      max_tokens: Math.max(MAX_TOKENS, base.max_tokens ?? 0),
      messages: [
        { role: "system", content: system },
        {
          role: "user",
          content:
            "picture" in source
              ? [
                  { type: "text", text: "Write the prompt for this picture." },
                  { type: "image_url", image_url: { url: source.picture } },
                ]
              : `Rough prompt:\n${source.words}`,
        },
      ],
    },
    signal,
  );
  for await (const event of stream) {
    const delta = event.choices?.[0]?.delta?.content;
    if (typeof delta !== "string" || !delta) continue;
    raw += delta;
    const shown = visibleRewrite(raw).trim();
    if (shown) onText(shown);
  }
  const text = visibleRewrite(raw).trim();
  if (!text) throw new Error("The model returned nothing. Try another one.");
  return text;
}
