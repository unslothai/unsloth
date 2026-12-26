// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { getInferenceStatus, streamChatCompletions } from "@/features/chat/api/chat-api";
import {
  buildExternalModelId,
  type ExternalProviderConfig,
  isDecisionConnection,
  providerModelSupportsVision,
} from "@/features/chat/external-providers";
import { visibleRewrite } from "@/features/chat/prompt-enhance";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { buildShortRequest } from "@/features/chat/utils/chat-title";
import { fitImageDataUrl } from "@/lib/image-fit";

export interface DescribeModel {
  id: string;
  name: string;
  provider: string | null;
}

const DESCRIBE_SYSTEM_PROMPT = [
  "You write prompts for an image generator.",
  "Look at the picture and write one prompt that would recreate it.",
  "Cover the subject, setting, composition, lighting, colours and the medium or style, and quote any readable text.",
  "Write one plain paragraph of 40 to 120 words, starting with the subject.",
  "Reply with the prompt only.",
].join(" ");
const DESCRIBE_MAX_TOKENS = 1024;
export const DESCRIBE_IMAGE_SIDE = 1024;

function connectedVisionModels(providers: readonly ExternalProviderConfig[]): DescribeModel[] {
  const rows = providers
    .filter((p) => !isDecisionConnection(p))
    .flatMap((p) =>
      p.models.map((model) => ({
        id: buildExternalModelId(p.id, model),
        name: model,
        provider: p.name,
        vision: providerModelSupportsVision(p.providerType, model),
      })),
    );
  return [...rows.filter((m) => m.vision === true), ...rows.filter((m) => m.vision === null)];
}

export async function listDescribeModels(signal?: AbortSignal): Promise<DescribeModel[]> {
  const { providers, connectionsEnabled } = useExternalProvidersStore.getState();
  const connected = connectionsEnabled ? connectedVisionModels(providers) : [];
  const status = await getInferenceStatus(signal).catch(() => null);
  const local =
    status?.active_model && status.is_vision && !status.is_audio && !status.is_diffusion
      ? [{ id: status.active_model, name: status.active_model.split("/").pop() ?? status.active_model, provider: null }]
      : [];
  return [...local, ...connected];
}

export async function describeImage(
  model: string,
  image: string,
  signal: AbortSignal,
  onText: (text: string) => void,
): Promise<string> {
  const base = await buildShortRequest(model, "", DESCRIBE_SYSTEM_PROMPT);
  if (!base) throw new Error("This model is not available right now.");
  const picture = await fitImageDataUrl(image, DESCRIBE_IMAGE_SIDE, true);
  let raw = "";
  const stream = streamChatCompletions(
    {
      ...base,
      max_tokens: Math.max(DESCRIBE_MAX_TOKENS, base.max_tokens ?? 0),
      messages: [
        { role: "system", content: DESCRIBE_SYSTEM_PROMPT },
        {
          role: "user",
          content: [
            { type: "text", text: "Write the prompt for this picture." },
            { type: "image_url", image_url: { url: picture } },
          ],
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
