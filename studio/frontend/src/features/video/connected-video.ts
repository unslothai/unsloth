// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { buildExternalModelId, parseExternalModelId } from "../chat/external-providers.ts";
import type { ConnectedVideoModel, VideoGenerateProgress, VideoGenerateRequest } from "./api.ts";

export interface ConnectedVideoSettings {
  duration: number | null;
  ratio: string | null;
  choices: Readonly<Record<string, string>>;
}

export const NO_CONNECTED_SETTINGS: ConnectedVideoSettings = { duration: null, ratio: null, choices: {} };

const text = (value: unknown): string | null => (typeof value === "string" ? value : null);

export function parseConnectedSettings(raw: string | null): ConnectedVideoSettings {
  try {
    const kept = JSON.parse(raw ?? "") as Partial<ConnectedVideoSettings> | null;
    return {
      duration: typeof kept?.duration === "number" ? kept.duration : null,
      ratio: text(kept?.ratio),
      choices: Object.fromEntries(Object.entries(kept?.choices ?? {}).filter(([, value]) => text(value) !== null)),
    };
  } catch {
    return NO_CONNECTED_SETTINGS;
  }
}

export function connectedVideoId(model: Pick<ConnectedVideoModel, "provider_id" | "id">): string {
  return buildExternalModelId(model.provider_id, model.id);
}

export function findConnectedVideo(
  models: readonly ConnectedVideoModel[],
  id: string | null | undefined,
): ConnectedVideoModel | null {
  const parsed = id ? parseExternalModelId(id) : null;
  if (!parsed) return null;
  return models.find((m) => m.provider_id === parsed.providerId && m.id === parsed.modelId) ?? null;
}

/** Never another account's connection; a clip loaded from a file names none, only its model. */
export function connectedVideoForRestore(
  models: readonly ConnectedVideoModel[],
  video: { generator?: string | null; model?: string | null; model_kind?: string | null },
  current: string | null,
): ConnectedVideoModel | null {
  if (video.generator) return findConnectedVideo(models, video.generator);
  if (video.model_kind !== "connection") return null;
  const offering = models.filter((m) => m.label === video.model);
  return findConnectedVideo(offering, current) ?? (offering.length === 1 ? offering[0] : null);
}

/** A file from someone else can move Run on from this computer to a model that costs money, so it is said. */
export function connectedRestoreNote(
  made: string | null | undefined,
  connection: ConnectedVideoModel | null,
  current: string | null,
  models: readonly ConnectedVideoModel[],
): string | undefined {
  if (!connection) {
    if (!made) return undefined;
    return models.some((m) => m.label === made)
      ? `This clip was made with ${made}. Choose it under Run on: more than one provider offers it.`
      : `This clip was made with ${made}, which is not connected now.`;
  }
  if (connectedVideoId(connection) === current) return undefined;
  return `Run on is now ${connection.label}. ${connection.provider_name} charges for each clip.`;
}

export function connectedVideoSettings(
  model: ConnectedVideoModel,
  kept: ConnectedVideoSettings,
): { duration: number; ratio: string; choices: Record<string, string> } {
  return {
    duration:
      kept.duration !== null && model.durations.includes(kept.duration) ? kept.duration : model.default_duration,
    ratio: kept.ratio !== null && model.ratios.includes(kept.ratio) ? kept.ratio : model.default_ratio,
    choices: Object.fromEntries(
      model.choices.map((c) => [c.field, c.options.includes(kept.choices[c.field]) ? kept.choices[c.field] : c.default]),
    ),
  };
}

export function connectedVideoRequest(
  model: ConnectedVideoModel,
  kept: ConnectedVideoSettings,
  inputs: { prompt: string; negativePrompt: string; firstFrame: string | null; lastFrame: string | null },
): VideoGenerateRequest {
  const { duration, ratio, choices } = connectedVideoSettings(model, kept);
  const changed = Object.fromEntries(
    model.choices.filter((c) => choices[c.field] !== c.default).map((c) => [c.field, choices[c.field]]),
  );
  const first = model.supports_first_frame ? (inputs.firstFrame ?? undefined) : undefined;
  return {
    generator: connectedVideoId(model),
    prompt: inputs.prompt,
    negative_prompt: (model.supports_negative_prompt && inputs.negativePrompt.trim()) || undefined,
    duration_s: duration,
    aspect_ratio: ratio,
    first_frame: first,
    last_frame: first && model.supports_last_frame ? (inputs.lastFrame ?? undefined) : undefined,
    ...(Object.keys(changed).length > 0 ? { connection_options: changed } : {}),
  };
}

const PHASES: Readonly<Record<string, string>> = {
  submitting: "Sending the request…",
  downloading: "Downloading the clip…",
  saving: "Saving the clip…",
};

export function connectedPhaseLabel(progress: Pick<VideoGenerateProgress, "phase" | "provider">): string {
  const phase = progress.phase ?? "";
  if (phase in PHASES) return PHASES[phase];
  const provider = progress.provider || "The provider";
  return phase === "queued" ? `Waiting in ${provider}'s queue…` : `${provider} is making the clip…`;
}
