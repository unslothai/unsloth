// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { create } from "zustand";

import { type ViewerImage, isInMessage, openImageViewer, placeEdit, retainPhoto } from "@/components/image-viewer";
import { AUTH_SESSION_CLEARED_EVENT, authFetch, getAuthSessionEpoch } from "@/features/auth";
import { loadSavedModelSettings } from "@/features/media-catalog/saved-model-settings";
import { translate } from "@/i18n";
import { diffusionStagingEntries } from "@/lib/diffusion-pipeline-load-target";
import { notifyGalleryChanged } from "@/lib/gallery-flags";
import { toast } from "@/lib/toast";
import {
  type DiffusionGenerateProgress,
  type DiffusionGenerateRequest,
  type DiffusionLoadRequest,
  type GalleryImage,
  type ImageQueueJob,
  cancelDiffusionQueueJob,
  deleteGalleryImage,
  enqueueDiffusionImage,
  fetchGalleryBlob,
  generateDiffusionImage,
  getDiffusionDownloadPlan,
  getDiffusionLoadProgress,
  getDiffusionStatus,
  getGenerateProgress,
  listDiffusionQueue,
  loadDiffusionModel,
  parseJson,
} from "../api";
import { cancelConnectionImageGeneration } from "../connection-cancel";
import { ORDERED_NOTICE, followOrder, stillOrderedNotice } from "../connection-run";
import { type EditModelOffer, patchEditDownload, plannedBody, useEditDownload } from "./edit-download";
import type { Box } from "./edit-geometry";
import { type UnfinishedEdit, forgetEdit, rememberEdit, unfinishedKey } from "./edit-unfinished";
import { type EditModel, type LoadedEditModel, type ReadyEditModel, type EditSource, arrivingModel, editWorkflow, sourceFields } from "./edit-models";

export type EditTool = "describe" | "cutout" | "erase" | "extend";

export interface EditJob {
  key: string;
  tool: EditTool;
  phase: "loading" | "waiting" | "running";
  progress: DiffusionGenerateProgress | null;
  canvas: (Box & { of: { width: number; height: number } }) | null;
  stopping: boolean;
}

export const useEditJob = create<{ job: EditJob | null }>(() => ({ job: null }));

export interface EditHost {
  key: string;
  onEdited: (image: GalleryImage, show: boolean, from: string) => void;
}

let host: EditHost | null = null;

export function setEditHost(next: EditHost): () => void {
  host = next;
  return () => {
    if (host === next) host = null;
  };
}

export function originalOf(image: Pick<GalleryImage, "id" | "sources">): (() => Promise<Blob>) | undefined {
  return image.sources?.init
    ? () => fetchGalleryBlob(`/api/inference/images/gallery/${image.id}/source/init`)
    : undefined;
}

export function galleryViewerImage(image: GalleryImage): ViewerImage {
  return {
    key: `image:${image.id}`,
    title: image.prompt,
    fileName: `unsloth-${image.id.slice(0, 8)}.png`,
    load: () => fetchGalleryBlob(image.url),
    libraryId: `image:${image.id}`,
    galleryId: image.id,
    unsent: isInMessage(`image:${image.id}`),
    before: originalOf(image),
    remove: { run: () => deleteGalleryImage(image.id) },
  };
}

export function deliver(key: string, image: GalleryImage): void {
  notifyGalleryChanged("images");
  const shown = host?.key === key;
  host?.onEdited(image, shown, key);
  if (shown) return;
  toast.success(translate("imageEdit.ready"), {
    action: {
      label: translate("imageEdit.open"),
      onClick: () => setTimeout(() => openImageViewer([galleryViewerImage(image)])),
    },
  });
}

class Stopped extends Error {}

export class NotDrawn extends Error {}

const POLL_MS = 700;
const pause = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function load(
  source: { id: string; label: string; detail: string | null; body: DiffusionLoadRequest },
  stopped: () => boolean,
): Promise<LoadedEditModel> {
  await loadDiffusionModel(source.body);
  for (let quiet = 0; quiet < 6; ) {
    if (stopped()) throw new Stopped();
    const { phase, error } = await getDiffusionLoadProgress().catch(() => ({ phase: null, error: null }));
    if (phase === "error") throw new Error(error || translate("imageEdit.loadFailed", { model: source.label }));
    if (phase === "ready") break;
    if (phase === null) quiet += 1;
    await pause(POLL_MS);
  }
  const status = await getDiffusionStatus();
  if (!status.loaded) throw new Error(translate("imageEdit.loadFailed", { model: source.label }));
  if (!editWorkflow(status.workflows)) throw new Error(translate("imageEdit.cannotEdit", { model: source.label }));
  return { kind: "loaded", id: source.id, label: source.label, detail: source.detail, status };
}

async function loadDownloaded(
  { id, label, detail, source }: Extract<EditModel, { kind: "downloaded" }>,
  stopped: () => boolean,
): Promise<LoadedEditModel> {
  const { model_path, model_kind } = source;
  const gguf_filename = source.gguf_filename ?? undefined;
  const body = { model_path, model_kind, gguf_filename };
  const plan = await getDiffusionDownloadPlan(body).catch(() => null);
  if (stopped()) throw new Stopped();
  const entries = plan && !plan.plan_failed && !plan.incompatible_reason
    ? diffusionStagingEntries(plan.entries, model_path, { filename: gguf_filename })
    : [];
  if (!plan || entries.length === 0 || useEditDownload.getState().now) {
    return load({ id, label, detail, body: { ...body, download_dir: plan?.download_dir ?? undefined } }, stopped);
  }
  const arriving = fetchEditModel({ id, label, detail, body: plannedBody(body, plan), entries });
  return arriving.ready.catch(() => {
    throw new Stopped();
  });
}

export function fetchEditModel(offer: EditModelOffer): Extract<EditModel, { kind: "arriving" }> {
  let stopped = false;
  let onDisk = () => {};
  let stop = () => {};
  let failed = () => {};
  const ready = new Promise<void>((resolve, reject) => {
    onDisk = resolve;
    stop = () => {
      stopped = true;
      reject(new Stopped());
    };
    failed = () => reject(new Error(translate("settings.general.rag.rerank.unfinished")));
  }).then(() => {
    patchEditDownload({ phase: "loading" });
    return load({ ...offer, body: { ...offer.body, local_files_only: true } }, () => stopped);
  });
  const now = { offer, phase: "downloading", progress: null, onDisk, stop, failed, ready } as const;
  useEditDownload.setState({ now });
  if (offer.entries.length === 0) onDisk();
  void ready
    .then(
      () => {
        if (!useEditJob.getState().job) toast.success(translate("imageEdit.modelReady", { model: offer.label }));
      },
      (error) => {
        if (error instanceof Stopped) return;
        toast.error(translate("imageEdit.failedModel", { model: offer.label }), {
          description: error instanceof Error ? error.message : undefined,
        });
      },
    )
    .finally(() => useEditDownload.setState({ now: null }));
  return arrivingModel(now);
}

async function recordOf(id: string): Promise<GalleryImage> {
  const { images } = await parseJson<{ images: GalleryImage[] }>(
    await authFetch(`/api/inference/images/gallery/${id}/versions`),
  );
  const found = images.find((image) => image.id === id);
  if (!found) throw new Error(translate("imageEdit.noResult"));
  return found;
}

const patch = (change: Partial<EditJob>) =>
  useEditJob.setState(({ job }) => ({ job: job && { ...job, ...change } }));

async function runHere(body: DiffusionGenerateRequest, stop: { asked: boolean }): Promise<GalleryImage> {
  let job: ImageQueueJob = await enqueueDiffusionImage(body);
  let told = false;
  while (job.status === "queued" || job.status === "running") {
    if (stop.asked && !told) {
      told = true;
      await cancelDiffusionQueueJob(job.id);
    }
    patch({ phase: job.status === "running" ? "running" : "waiting" });
    await pause(POLL_MS);
    const progress = job.status === "running" ? await getGenerateProgress().catch(() => null) : null;
    if (progress?.active) patch({ progress });
    const jobs = await listDiffusionQueue().catch(() => null);
    const now = jobs?.find((other) => other.id === job.id);
    if (jobs && !now) throw stop.asked ? new Stopped() : new Error(translate("imageEdit.noResult"));
    if (now) job = now;
  }
  if (job.status === "cancelled") throw new Stopped();
  if (job.status === "failed" || !job.image_ids[0]) throw new Error(job.error ?? translate("imageEdit.noResult"));
  return recordOf(job.image_ids[0]);
}

async function runThere(body: DiffusionGenerateRequest, stop: { asked: boolean }): Promise<GalleryImage> {
  patch({ phase: "running" });
  // Not crypto.randomUUID: a LAN Studio over plain http is not a secure context.
  const id = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
  let done = false;
  const sent = generateDiffusionImage(body, { id, more: false });
  const order = followOrder(sent, (reason) =>
    toast.error(translate("imageStop.failed", { reason }), { id: ORDERED_NOTICE.id }),
  );
  void (async () => {
    let told = false;
    while (true) {
      await pause(POLL_MS);
      if (done) return;
      if (stop.asked && !told) {
        told = true;
        const { ordered = 0 } = (await cancelConnectionImageGeneration(undefined, id).catch(() => undefined)) ?? {};
        if (!done && ordered > 0) {
          order.leave();
          void sent.then(() => notifyGalleryChanged("images"), () => {});
          toast.info(stillOrderedNotice(ordered), ORDERED_NOTICE);
          return;
        }
      }
      const progress = await getGenerateProgress().catch(() => null);
      if (!done && progress?.active) patch({ progress });
    }
  })();
  try {
    return (await order.result).images[0];
  } catch (error) {
    throw stop.asked ? new Stopped() : error;
  } finally {
    done = true;
  }
}

const charged = (model: EditModel): boolean => model.kind === "connected" && !model.source.remote;

let stopRequest: { asked: boolean } | null = null;

export function stopEdit(): void {
  if (stopRequest) stopRequest.asked = true;
  if (useEditJob.getState().job?.phase === "loading") useEditDownload.getState().now?.stop();
  patch({ stopping: true });
}

if (typeof window !== "undefined") window.addEventListener(AUTH_SESSION_CLEARED_EVENT, stopEdit);

export async function startEdit(ask: {
  key: string;
  tool: EditTool;
  model: EditModel;
  canvas?: EditJob["canvas"];
  request: (model: ReadyEditModel) => DiffusionGenerateRequest;
  finish?: { run: (made: GalleryImage, goOn: () => void) => Promise<GalleryImage>; later: Pick<UnfinishedEdit, "name" | "from" | "step"> };
  again?: () => void;
}): Promise<boolean> {
  if (useEditJob.getState().job) return false;
  const release = retainPhoto(ask.key);
  const epoch = getAuthSessionEpoch();
  const stop = { asked: false };
  const stillOurs = () => {
    if (getAuthSessionEpoch() !== epoch) throw new Stopped();
  };
  const goOn = () => {
    stillOurs();
    if (stop.asked) throw new Stopped();
  };
  let unfinished: string | null = null;
  let paid = false;
  const key = ask.finish && unfinishedKey();
  stopRequest = stop;
  useEditJob.setState({
    job: {
      key: ask.key,
      tool: ask.tool,
      phase: ask.model.kind === "downloaded" || ask.model.kind === "arriving" ? "loading" : "waiting",
      progress: null,
      canvas: ask.canvas ?? null,
      stopping: false,
    },
  });
  try {
    const model =
      ask.model.kind === "downloaded"
        ? await loadDownloaded(ask.model, () => stop.asked)
        : ask.model.kind === "arriving"
          ? await ask.model.ready.catch(() => {
              throw new Stopped();
            })
          : ask.model;
    if (model.kind === "loaded") await loadSavedModelSettings();
    goOn();
    if (key && ask.finish) rememberEdit({ key, at: Date.now(), ...ask.finish.later });
    const drawOnce = async (): Promise<GalleryImage> => {
      const body = key ? { ...ask.request(model), unfinished: key } : ask.request(model);
      const made = await (model.kind === "connected" ? runThere(body, stop) : runHere(body, stop));
      stillOurs();
      if (!ask.finish) return made;
      // A picture a connected model made is kept even when Stop comes during the last step.
      unfinished = model.kind === "connected" ? null : made.id;
      try {
        return await ask.finish.run(made, goOn);
      } catch (error) {
        if (error instanceof NotDrawn && !charged(model)) {
          unfinished = null;
          await deleteGalleryImage(made.id).catch(() => undefined);
        }
        throw error;
      }
    };
    const kept = await drawOnce().catch((error) => {
      if (!(error instanceof NotDrawn)) throw error;
      paid = charged(model);
      if (paid) throw error;
      goOn();
      patch({ progress: null });
      return drawOnce();
    });
    stillOurs();
    const name = await placeEdit(ask.key, { picture: () => fetchGalleryBlob(kept.url), cutout: kept.workflow === "cutout" });
    stillOurs();
    name?.(`image:${kept.id}`);
    deliver(ask.key, kept);
    return true;
  } catch (error) {
    if (getAuthSessionEpoch() === epoch) {
      if (error instanceof NotDrawn) {
        toast.error(translate("imageEdit.notExtended"), {
          description: paid
            ? translate("imageEdit.notExtendedPaid", { mark: translate("imageEdit.unfinished") })
            : translate("imageEdit.notExtendedHint"),
          duration: 20_000,
          action: ask.again && host?.key === ask.key && { label: translate("library.empty.tryAgain"), onClick: ask.again },
        });
      } else if (!(error instanceof Stopped)) {
        toast.error(translate("imageEdit.failed"), {
          description: error instanceof Error ? error.message : undefined,
        });
      }
      if (unfinished && error instanceof Stopped) void deleteGalleryImage(unfinished).catch(() => undefined);
    }
    return false;
  } finally {
    release?.();
    if (key) forgetEdit(key);
    stopRequest = null;
    useEditJob.setState({ job: null });
  }
}

export async function saveCopy(
  copy: { image: string; workflow: "resize" | "cutout" | "markup" | "erase"; prompt: string; from?: EditSource },
): Promise<GalleryImage> {
  return parseJson(
    await authFetch("/api/inference/images/gallery", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        image: copy.image,
        workflow: copy.workflow,
        prompt: copy.prompt,
        ...sourceFields(copy.from),
      }),
    }),
  );
}

export async function keepCopy(
  key: string,
  copy: Parameters<typeof saveCopy>[0],
  name?: Awaited<ReturnType<typeof placeEdit>>,
): Promise<boolean> {
  const epoch = getAuthSessionEpoch();
  try {
    const image = await saveCopy(copy);
    if (getAuthSessionEpoch() !== epoch) return false;
    name?.(`image:${image.id}`);
    deliver(key, image);
    return true;
  } catch (error) {
    toast.error(translate("imageEdit.saveFailed"), {
      description: error instanceof Error ? error.message : undefined,
    });
    return false;
  }
}
