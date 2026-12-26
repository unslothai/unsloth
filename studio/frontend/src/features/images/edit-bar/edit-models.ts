// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useMemo, useState } from "react";

import { useImageCatalog } from "@/features/media-catalog/use-media-catalog";
import { modelDisplayName } from "@/features/model-picker";
import { curatedDisplayNameFor } from "@/features/model-picker/components/model-selector/model-catalog";
import { withLoadedPrecision } from "@/features/model-picker/components/model-selector/loaded-precision-trigger";
import { useDenseQuantSchemes, useHostClass, useSlowMediaRows } from "@/hooks/use-host-class";
import { loadedTransformerPrecisionLabel } from "@/lib/resolved-precision";

import {
  type ChatImageModel,
  type DiffusionConditioning,
  type DiffusionGenerateRequest,
  type DiffusionStatus,
  getDiffusionStatus,
  listChatImageModels,
} from "../api";
import { useImageConnections } from "../connected-models-api";
import { matchSizeOmitted, resolveEditSize, seedMatchResolution } from "../edit-conditioning";
import { sizeLimitsFrom } from "../image-size";
import { type ConnectedImageModel, connectedConditioning, connectedModelId } from "../lib/connected-models";
import { type EditDownload, useEditDownload } from "./edit-download";

export type EditModel = { id: string; label: string; detail: string | null } & (
  | { kind: "loaded"; status: DiffusionStatus }
  | { kind: "downloaded"; source: ChatImageModel }
  | { kind: "connected"; source: ConnectedImageModel }
  | { kind: "arriving"; ready: Promise<LoadedEditModel> }
);
export type LoadedEditModel = Extract<EditModel, { kind: "loaded" }>;
export type ReadyEditModel = Extract<EditModel, { kind: "loaded" | "connected" }>;

const PICK_KEY = "unsloth_image_edit_model";
const EDIT_TIER = 1024;
const LEAST_TIER = 512;

type EditWorkflow = "edit" | "reference";

export function editWorkflow(workflows: readonly string[] | null | undefined): EditWorkflow | null {
  return workflows?.includes("edit") ? "edit" : workflows?.includes("reference") ? "reference" : null;
}

type NameOf = (repo: string) => string;

function loadedModel(status: DiffusionStatus | null, nameOf: NameOf): EditModel | null {
  if (!status?.loaded || status.yours === false || !editWorkflow(status.workflows)) return null;
  const name = nameOf(status.display_repo_id ?? status.repo_id ?? "");
  const { name: label } = withLoadedPrecision({ name }, loadedTransformerPrecisionLabel(status));
  return { kind: "loaded", id: `local:${status.repo_id}:${status.gguf_filename ?? ""}`, label, detail: status.gguf_variant ?? null, status };
}

export function editModels(
  status: DiffusionStatus | null,
  downloaded: readonly ChatImageModel[],
  connected: readonly ConnectedImageModel[],
  nameOf: NameOf,
): EditModel[] {
  const loaded = loadedModel(status, nameOf);
  return [
    ...(loaded ? [loaded] : []),
    ...downloaded
      .filter((model) => !(loaded && model.loaded))
      .map((source): EditModel => ({
        kind: "downloaded",
        id: `local:${source.model_path}:${source.gguf_filename ?? ""}`,
        label: nameOf(source.repo_id ?? source.name),
        detail: source.quant,
        source,
      })),
    ...connected
      .filter((model) => !model.remote || editWorkflow(model.remote.workflows))
      .map((source): EditModel => ({
        kind: "connected",
        id: connectedModelId(source),
        label: source.label,
        detail: source.provider_name,
        source,
      })),
  ];
}

export const arrivingModel = ({ offer: { id, label, detail }, ready }: EditDownload): EditModel => ({ kind: "arriving", id, label, detail, ready });

/** Never a connected model in place of a local pick: the picture would leave this computer, and may cost money. */
export function chosenModel(models: readonly EditModel[], picked: string | null, listed: boolean): EditModel | null {
  const own = models.find((option) => option.id === picked);
  if (own) return own;
  const first = models[0];
  if (!first || (first.kind === "connected" && (!listed || picked?.startsWith("local:")))) return null;
  return first;
}

function readPick(): string | null {
  try {
    return localStorage.getItem(PICK_KEY);
  } catch {
    return null;
  }
}

export function useEditModels(busy: boolean) {
  const [status, setStatus] = useState<DiffusionStatus | null>(null);
  const [downloaded, setDownloaded] = useState<ChatImageModel[]>([]);
  const [known, setKnown] = useState(false);
  const [listed, setListed] = useState(false);
  const [picked, setPicked] = useState(readPick);
  const { models: connected } = useImageConnections();
  const arriving = useEditDownload((state) => state.now);
  const catalog = useImageCatalog();
  const host = useHostClass();
  const dense = useDenseQuantSchemes();
  const slow = useSlowMediaRows();
  // The names the Images prompt bar shows.
  const nameOf = useCallback(
    (repo: string) => curatedDisplayNameFor(repo, catalog, host, dense, slow) ?? modelDisplayName(repo),
    [catalog, host, dense, slow],
  );
  const refresh = useCallback(async () => {
    const [now, onDisk] = await Promise.allSettled([getDiffusionStatus(), listChatImageModels(true)]);
    if (now.status === "fulfilled") setStatus(now.value);
    if (onDisk.status === "fulfilled") setDownloaded(onDisk.value);
    setListed(now.status === "fulfilled" && onDisk.status === "fulfilled");
    setKnown(true);
  }, []);
  useEffect(() => {
    if (!busy && !arriving) void refresh();
  }, [busy, arriving, refresh]);
  const models = useMemo(
    () => [...(arriving ? [arrivingModel(arriving)] : []), ...editModels(status, downloaded, connected, nameOf)],
    [arriving, status, downloaded, connected, nameOf],
  );
  const model = chosenModel(models, picked, listed);
  const pick = (id: string) => {
    setPicked(id);
    try {
      localStorage.setItem(PICK_KEY, id);
    } catch {
    }
  };
  return { models, model, known, pick };
}

function conditioningOf(model: EditModel): DiffusionConditioning | null {
  if (model.kind === "loaded") return model.status.conditioning ?? null;
  return model.kind === "connected" ? connectedConditioning(model.source) : null;
}

function workflowOf(model: ReadyEditModel): EditWorkflow | null {
  if (model.kind === "loaded") return editWorkflow(model.status.workflows);
  return model.source.remote ? editWorkflow(model.source.remote.workflows) : "edit";
}

export function maxReferences(model: EditModel | null): number {
  if (!model) return 0;
  if (model.kind === "downloaded" || model.kind === "arriving") return 3;
  const conditioning = conditioningOf(model);
  if (!conditioning || !(workflowOf(model) === "reference" || conditioning.unified_edit || conditioning.multi_image_edit)) return 0;
  return Math.max(0, conditioning.max_condition_images - 1);
}

/** Where the picture comes from: a gallery picture, or the file itself when the gallery does not have it. */
export interface EditSource {
  galleryId?: string;
  original?: string;
  temporaryChat?: string;
}

export const sourceFields = ({ galleryId, original, temporaryChat }: EditSource = {}) => ({
  source_image_id: galleryId,
  source_image: galleryId ? undefined : original,
  temporary_chat: temporaryChat,
});

export function editRequest(
  model: ReadyEditModel,
  ask: { prompt: string; title: string; image: string; width: number; height: number; references?: readonly string[]; from?: EditSource },
): DiffusionGenerateRequest {
  const conditioning = conditioningOf(model);
  const limits = sizeLimitsFrom(conditioning);
  const remote = model.kind === "connected" ? model.source.remote : null;
  const family = model.kind === "loaded" ? model.status.family : remote?.family;
  const source = { width: ask.width, height: ask.height };
  const tier = Math.min(EDIT_TIER, Math.max(LEAST_TIER, Math.sqrt(source.width * source.height)));
  const size = matchSizeOmitted(family)
    ? {}
    : resolveEditSize(
        "source",
        source,
        seedMatchResolution(tier, conditioning?.edit_output_resolution, limits.maxSide),
        source,
        limits,
        family,
      );
  const references = (ask.references ?? []).slice(0, maxReferences(model));
  return {
    prompt: ask.prompt,
    saved_prompt: ask.title === ask.prompt ? undefined : ask.title,
    ...size,
    workflow: workflowOf(model) ?? "edit",
    init_image: ask.image,
    reference_images: references.length > 0 ? references : undefined,
    seed: Math.floor(Math.random() * 2 ** 32),
    seed_is_random: true,
    ...sourceFields(ask.from),
    live_preview: true,
    ...(remote || (model.kind === "loaded" && model.status.supports_prompt_upsampler) ? { enhance_prompt: false } : {}),
    ...(remote ? { steps: remote.defaults.steps, guidance: remote.defaults.guidance } : {}),
    ...(model.kind === "connected" ? { provider_id: model.source.provider_id, model: model.source.id } : {}),
  };
}
