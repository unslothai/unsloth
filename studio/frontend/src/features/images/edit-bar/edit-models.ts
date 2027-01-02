// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useMemo, useState } from "react";

import { savedSettingsFor } from "@/features/media-catalog/saved-settings-store";
import { translate } from "@/i18n";
import { loadedMediaName, mediaModelName } from "@/lib/loaded-media-name";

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
import { DEFAULT_GEN, maxStepsFor } from "../image-generation-defaults";
import { sizeLimitsFrom } from "../image-size";
import { type ConnectedImageModel, connectedConditioning, connectedModelId } from "../lib/connected-models";
import { type EditDownload, useEditDownload } from "./edit-download";

/** `also`: its other name, the repository or the folder on disk. */
export type EditModel = { id: string; also?: string; label: string; detail: string | null } & (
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

const splitsIntoLayers = (family: string | null | undefined) => family === "qwen-image-layered";

const localId = (path: string | null | undefined, file: string | null | undefined) => `local:${path}:${file ?? ""}`;

function loadedModel(status: DiffusionStatus | null, downloaded: readonly ChatImageModel[]): EditModel | null {
  if (!status?.loaded || status.yours === false || !editWorkflow(status.workflows) || splitsIntoLayers(status.family)) return null;
  const { name = "", quant = null } = loadedMediaName(status) ?? {};
  const onDisk = downloaded.find((model) => model.loaded);
  return {
    kind: "loaded",
    id: localId(status.repo_id, status.gguf_filename),
    also: onDisk && localId(onDisk.model_path, onDisk.gguf_filename),
    label: name,
    detail: quant,
    status,
  };
}

export function editModels(
  status: DiffusionStatus | null,
  downloaded: readonly ChatImageModel[],
  connected: readonly ConnectedImageModel[],
): EditModel[] {
  const loaded = loadedModel(status, downloaded);
  return [
    ...(loaded ? [loaded] : []),
    ...downloaded
      .filter((model) => !(loaded && model.loaded))
      .map((source): EditModel => {
        const { name, quant } = mediaModelName(source.repo_id ?? source.model_path, source.gguf_filename, source.quant);
        return {
          kind: "downloaded",
          id: localId(source.model_path, source.gguf_filename),
          also: source.repo_id ? localId(source.repo_id, source.gguf_filename) : undefined,
          label: name,
          detail: quant,
          source,
        };
      }),
    ...connected
      .filter(({ remote }) => !remote || (editWorkflow(remote.workflows) && !splitsIntoLayers(remote.family)))
      .map((source): EditModel => ({
        kind: "connected",
        id: connectedModelId(source),
        label: source.label,
        detail: source.provider_name,
        source,
      })),
  ];
}

export const arrivingModel = ({ offer: { id, label, detail }, ready }: EditDownload): Extract<EditModel, { kind: "arriving" }> => ({ kind: "arriving", id, label, detail, ready });

const isPicked = ({ id, also }: EditModel, picked: EditPick) =>
  [picked.id, picked.also].some((name) => name !== undefined && (name === id || name === also));

export function missingPick(models: readonly EditModel[], picked: EditPick | null): EditPick | null {
  if (!picked || models[0]?.kind === "arriving" || models.some((option) => isPicked(option, picked))) return null;
  const loaded = loadedId(models);
  return loaded === null || loaded === picked.over ? picked : null;
}

/** Never a connected model in place of a local pick: the picture would leave this computer, and may cost money. */
export function chosenModel(models: readonly EditModel[], picked: EditPick | null, listed: boolean): EditModel | null {
  if (missingPick(models, picked)) return null;
  const own = picked && models.find((option) => isPicked(option, picked));
  const loaded = loadedId(models);
  if (own && (loaded === null || loaded === own.id || loaded === picked.over)) return own;
  const first = models[0];
  if (!first || (first.kind === "connected" && (!listed || picked?.id.startsWith("local:")))) return null;
  return first;
}

/** A pick holds until another model that edits is loaded; `over` is the one that was loaded when it was made. */
export interface EditPick {
  id: string;
  over: string | null;
  also?: string;
  label?: string;
}

function pickLabel({ id, label }: EditPick): string {
  if (label) return label;
  const [, path, file] = /^local:(.*):([^:]*)$/.exec(id) ?? [];
  return path ? mediaModelName(path, file || null).name : translate("imageEdit.model");
}

export const loadedId = (models: readonly EditModel[]) => models.find(({ kind }) => kind === "loaded")?.id ?? null;

export function storedPick(text: string | null): EditPick | null {
  if (!text) return null;
  if (!text.startsWith("{")) return { id: text, over: null };
  try {
    const { id, over, also, label } = JSON.parse(text) as Partial<EditPick>;
    return typeof id === "string" ? { id, over: over ?? null, ...(also && { also }), ...(label && { label }) } : null;
  } catch {
    return null;
  }
}

function readPick(): EditPick | null {
  try {
    return storedPick(localStorage.getItem(PICK_KEY));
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
  const { models: connected, checking } = useImageConnections();
  const arriving = useEditDownload((state) => state.now);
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
    () => [...(arriving ? [arrivingModel(arriving)] : []), ...editModels(status, downloaded, connected)],
    [arriving, status, downloaded, connected],
  );
  const model = chosenModel(models, picked, listed);
  const loaded = loadedId(models);
  const keep = useCallback((next: EditPick) => {
    setPicked(next);
    try {
      localStorage.setItem(PICK_KEY, JSON.stringify(next));
    } catch {
    }
  }, []);
  if (picked && model?.kind === "loaded" && picked.over !== loaded && isPicked(model, picked)) setPicked({ ...picked, over: loaded });
  const pick = (id: string) => {
    const chosen = models.find((option) => option.id === id);
    keep({ id, over: loaded, also: chosen?.also, label: chosen?.label });
  };
  const missing = missingPick(models, picked);
  const reading = missing !== null && !missing.id.startsWith("local:") && checking?.length !== 0;
  const gone = missing && listed && !reading ? pickLabel(missing) : null;
  return { models, model, known: known && !reading, gone, pick };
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
  if (model.kind === "arriving") return 3;
  if (model.kind === "downloaded") return Math.max(0, (model.source.max_condition_images ?? 4) - 1);
  const conditioning = conditioningOf(model);
  if (!conditioning || !(workflowOf(model) === "reference" || conditioning.unified_edit || conditioning.multi_image_edit)) return 0;
  return Math.max(0, conditioning.max_condition_images - 1);
}

/** Called before a model is loaded too: a draft can hold more pictures than the model picked since takes. */
export function checkReferences(model: EditModel, count: number): void {
  const limit = maxReferences(model);
  if (count <= limit) return;
  throw new Error(limit === 0
    ? translate("imageEdit.noReferences")
    : translate("imageEdit.referenceLimit", { count: limit }));
}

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

function savedEditQuality(status: DiffusionStatus) {
  const repo = status.display_repo_id ?? status.repo_id;
  const saved = repo && savedSettingsFor("image", repo, status.gguf_filename);
  if (!saved) return {};
  const limit = maxStepsFor(status.family);
  return {
    steps: limit === null ? saved.steps : Math.min(saved.steps, limit),
    guidance: status.supports_guidance === false
      ? (status.generation_defaults?.guidance ?? DEFAULT_GEN.guidance)
      : saved.guidance,
  };
}

export function editRequest(
  model: ReadyEditModel,
  ask: { prompt: string; title: string; image: string; width: number; height: number; references?: readonly string[]; from?: EditSource; marked?: boolean },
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
  const references = ask.references ?? [];
  checkReferences(model, references.length);
  return {
    prompt: ask.prompt,
    saved_prompt: ask.title === ask.prompt ? undefined : ask.title,
    ...size,
    workflow: workflowOf(model) ?? "edit",
    init_image: ask.image,
    reference_images: references.length > 0 ? [...references] : undefined,
    seed: Math.floor(Math.random() * 2 ** 32),
    seed_is_random: true,
    ...sourceFields(ask.from),
    ...(ask.marked ? { init_has_marks: true } : {}),
    live_preview: true,
    ...(remote || (model.kind === "loaded" && model.status.supports_prompt_upsampler) ? { enhance_prompt: false } : {}),
    ...(model.kind === "loaded" ? savedEditQuality(model.status) : {}),
    ...(remote ? { steps: remote.defaults.steps, guidance: remote.defaults.guidance } : {}),
    ...(model.kind === "connected" ? { provider_id: model.source.provider_id, model: model.source.id } : {}),
  };
}
