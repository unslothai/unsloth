// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useCallback, useEffect, useRef, useState } from "react";
import type { DiffusionDownloadPlan } from "@/features/images/api";
import { getAudioDownloadPlan } from "@/features/audio/api";
import {
  type PickedEngine,
  engineModelKey,
  engineRequestField,
  readEngineChoices,
  withEngineChoice,
} from "../../images/lib/engine-choice";
import { type DownloadOffer, type DownloadOffersRequest, useDownloadOffers } from "@/features/media-catalog";
import { diffusionStagingEntries } from "@/lib/diffusion-pipeline-load-target";
import { diffusionFileKind } from "@/lib/diffusion-route-pick";
import { saysPyTorchIsMissing } from "@/lib/full-install-prompt";
import { LoadRequestError } from "@/lib/multi-model-refusal";
import { toast } from "@/lib/toast";
import { useInventoryVersion } from "../stores/inventory-events";
import { useHfTokenStore } from "../stores/hf-token-store";
import { inFlightMediaDownloadPlan } from "../lib/media-download-plan";
import {
  additionalAssetDownloads,
  selectDownloadEntries,
} from "../download-manager/required-assets";
import {
  type PendingAssetsDownload,
  RequiredAssetsDownloadDialog,
} from "../download-manager/required-assets-dialog";
import { enqueueHubDownload } from "../download-manager/use-hub-download-queue";
export type AssetRuntime = "images" | "video" | "audio";

class RefusedHereError extends Error {}
class NoEnginePackageError extends RefusedHereError {}
class IncompletePlanError extends Error {}

interface CardPlan {
  plan: DiffusionDownloadPlan;
  offers: DownloadOffersRequest | null;
  /** The build the plan is for, when it was not named by a file. */
  offer?: DownloadOffer;
}

/** A plan that says why this PC cannot run the model is an answer: the window shows it on its row. */
function assertRunsHere(plan: DiffusionDownloadPlan): void {
  if (plan.incompatible_reason)
    throw plan.incompatible_code === "no-engine-package"
      ? new NoEnginePackageError(plan.incompatible_reason)
      : new RefusedHereError(plan.incompatible_reason);
}

const DENSE = { transformer_quant: "none", text_encoder_quant: "none" } as const;
// What the two plan routes answer for a family Studio has no pipeline for (ERNIE-Image, Wan 2.2 I2V A14B).
const UNKNOWN_FAMILY = /is not a supported (?:diffusion image|text-to-video) model/;
// The image route's refusal of a GGUF or single file for a family that loads only as a full repository.
const FULL_REPOSITORY_ONLY = /^Unsloth cannot run .+ from a GGUF or a single file\./;
const NOTHING_PLANNED: CardPlan = { plan: { entries: [], total_bytes: 0, required_bytes: 0 }, offers: null };
/** The plan of the best build that is not refused. */
async function firstPlan(offers: DownloadOffersRequest): Promise<CardPlan> {
  let refusal: unknown;
  for (const next of offers.offers) {
    try {
      const { plan, offer } = await offers.planOf(next);
      assertRunsHere(plan);
      return { plan, offers: { ...offers, picked: next.kind }, offer };
    } catch (e) {
      if (e instanceof IncompletePlanError) throw e;
      refusal ??= e;
    }
  }
  throw refusal;
}
const isUnknownFamily = (e: unknown): boolean =>
  e instanceof Error && UNKNOWN_FAMILY.test(e.message);
const cannotRunFile = (e: unknown): e is Error =>
  e instanceof NoEnginePackageError || (e instanceof Error && FULL_REPOSITORY_ONLY.test(e.message));
// The server's memory refusals that hold only while other programs run.
const SHORT_FOR_NOW = /\bClose other (?:programs|applications)\b/;

function failedRequestTitle(e: unknown, pickedFile: boolean): string {
  if (e instanceof NoEnginePackageError) return "This file cannot run on this PC";
  if (cannotRunFile(e)) return "This file cannot run in Unsloth";
  // The plan routes answer 409 when a check before the plan refuses the model.
  if (!(e instanceof RefusedHereError || (e instanceof LoadRequestError && e.status === 409)))
    return "Could not check required files";
  if (saysPyTorchIsMissing(e.message)) return "This model needs PyTorch";
  if (SHORT_FOR_NOW.test(e.message)) return "Not enough free memory for this model";
  return pickedFile ? "This file cannot run on this PC" : "This model cannot run on this PC";
}

export function useRequiredAssetsDownload({
  repoId,
  filename,
  loadedFile,
  runtime,
  modelLabel,
}: {
  repoId: string;
  /** The file that was picked. */
  filename?: string;
  /** The one file of the repository that Studio loads. Nobody picked it, so the builds for this PC come first. */
  loadedFile?: string;
  runtime?: AssetRuntime;
  modelLabel?: string;
}) {
  const token = useHfTokenStore((s) => s.token);
  const [checking, setChecking] = useState(false);
  const [pending, setPending] = useState<PendingAssetsDownload | null>(null);
  const inventoryVersion = useInventoryVersion();
  const sequence = useRef(0);
  const starting = useRef(false);
  const readPlan = useCallback(async (
    inventory: number,
    of: { repoId: string; filename?: string; kind?: DownloadOffer["loadKind"]; dense?: boolean; engine?: PickedEngine },
  ) => {
    const kind = of.kind ?? diffusionFileKind(of.filename);
    const body = {
      model_path: of.repoId,
      gguf_filename: of.filename,
      model_kind: kind,
      hf_token: token || undefined,
      ...(of.dense && DENSE),
      // The Images page loads this file with the engine it was last given.
      ...(runtime === "images" &&
        kind === "gguf" && {
          engine: of.engine ?? engineRequestField(readEngineChoices()[engineModelKey(of.repoId, of.filename)]),
        }),
    };
    const plan: DiffusionDownloadPlan =
      runtime === "audio"
        ? await getAudioDownloadPlan(repoId, token || undefined)
        : await inFlightMediaDownloadPlan(
            runtime === "video" ? "video" : "images",
            body,
            inventory,
          );
    if (plan.plan_failed)
      throw new IncompletePlanError(
        "Required file information is incomplete. Please try again.",
      );
    return plan;
  }, [repoId, token, runtime]);
  const mediaRuntime = runtime === "images" || runtime === "video";
  const offersFor = useDownloadOffers(runtime === "video" ? "video" : "image");
  const fetchPlan = useCallback(async (inventory: number, dense = false): Promise<CardPlan> => {
    const own = { repoId, filename: filename ?? loadedFile, dense };
    const offers = mediaRuntime
      ? await offersFor(
          { repoId, filename, kind: filename ? diffusionFileKind(filename) : undefined },
          async (offer, engine) => {
            const plan = await readPlan(inventory, {
              ...offer,
              kind: offer.loadKind,
              dense: offer.precision === "none",
              engine,
            });
            return { plan, entries: diffusionStagingEntries(plan.entries, offer.repoId, offer) };
          },
        )
      : null;
    if (offers?.offers.some((o) => o.kind === "fast_fp8"))
      offers.offers = offers.offers.map((o) =>
        o.kind === "full"
          ? { ...o, note: `${o.note} Set Precision to Off on the ${runtime === "video" ? "Video" : "Images"} page to run it.` }
          : o,
      );
    if (offers && !filename && !dense) {
      const best = firstPlan(offers);
      if (offers.offers[0].kind !== "gguf") return best;
      // A GGUF is no better build for who has the model of this page here with all it needs.
      best.catch(() => undefined);
      const plan = await readPlan(inventory, own).catch(() => null);
      return plan?.required_bytes && !plan.total_bytes && !plan.incompatible_reason ? { plan, offers: null } : best;
    }
    const weighed = offers?.picked === "gguf" && offers.offers.find((o) => o.weighEngines);
    const plan = offers && weighed
      ? (await offers.planOf(weighed)).plan
      : await readPlan(inventory, own);
    assertRunsHere(plan);
    return { plan, offers };
  }, [repoId, filename, loadedFile, runtime, mediaRuntime, offersFor, readPlan]);
  const cached = useRef<{
    fetch: typeof fetchPlan;
    inventory: number;
    expires: number;
    promise: ReturnType<typeof fetchPlan>;
  } | null>(null);
  const resolvePlan = useCallback(() => {
    const previous = cached.current;
    if (
      previous &&
      previous.fetch === fetchPlan &&
      previous.inventory === inventoryVersion &&
      previous.expires > Date.now()
    )
      return previous.promise;
    const record = {
      fetch: fetchPlan,
      inventory: inventoryVersion,
      expires: Date.now() + 30_000,
      promise: fetchPlan(inventoryVersion),
    };
    cached.current = record;
    void record.promise.catch(() => {
      if (cached.current === record) cached.current = null;
    });
    return record.promise;
  }, [fetchPlan, inventoryVersion]);
  const [installed, setInstalled] = useState<{ plan: typeof resolvePlan } | null>(null);
  // Undefined while it is asked for, null when there is none to show.
  const [known, setKnown] = useState<{ asked: typeof resolvePlan; plan: CardPlan | null } | null>(null);
  const [note, setNote] = useState<{ plan: typeof resolvePlan; text: string } | null>(null);
  useEffect(() => {
    if (!runtime) return;
    let current = true;
    const timer = window.setTimeout(() => {
      void resolvePlan()
        .then((found) => {
          const { plan } = found;
          if (current) setKnown({ asked: resolvePlan, plan: found });
          if (current && plan.memory_notice)
            setNote({ plan: resolvePlan, text: plan.memory_notice });
          if (!current || !filename || diffusionFileKind(filename) !== "single_file") return;
          const missing = plan.entries.some(
            (entry) => entry.repo_id === repoId && entry.files.includes(filename),
          );
          setInstalled(missing ? null : { plan: resolvePlan });
        })
        .catch((e: unknown) => {
          // Download then takes the repository itself, so its size is the right one.
          if (current) setKnown({ asked: resolvePlan, plan: isUnknownFamily(e) ? NOTHING_PLANNED : null });
          if (current && cannotRunFile(e))
            setNote({ plan: resolvePlan, text: e.message });
          else if (current && isUnknownFamily(e))
            setNote({
              plan: resolvePlan,
              text: "Unsloth cannot run this model yet. You can download it for use in other programs.",
            });
        });
    }, 200);
    return () => {
      current = false;
      window.clearTimeout(timer);
    };
  }, [resolvePlan, runtime, repoId, filename]);
  useEffect(() => {
    ++sequence.current;
    setPending(null);
    setChecking(false);
    starting.current = false;
    return () => {
      ++sequence.current;
    };
  }, [fetchPlan, runtime]);
  const request = async (fallback: () => void, dense = false) => {
    if (!runtime) {
      fallback();
      return;
    }
    if (starting.current) return;
    starting.current = true;
    setChecking(true);
    const id = ++sequence.current;
    try {
      const found = await (dense ? fetchPlan(inventoryVersion, true) : resolvePlan());
      if (sequence.current !== id) return;
      if (!dense) setKnown({ asked: resolvePlan, plan: found });
      const { plan, offers, offer } = found;
      const entries = diffusionStagingEntries(plan.entries, offer?.repoId ?? repoId, {
        filename: offer?.filename ?? filename ?? loadedFile,
      });
      if ((offers && !filename && !dense && entries.length) || additionalAssetDownloads(entries).length)
        setPending({ entries, plan, offers: dense ? null : offers, offer });
      else if (entries.length)
        enqueueHubDownload(entries, { repoId, filename });
      else if (plan.required_bytes)
        toast.success("Nothing left to download", { description: "This model has all it needs on this PC." });
      else fallback();
    } catch (e) {
      if (sequence.current !== id) return;
      if (isUnknownFamily(e)) {
        fallback();
        return;
      }
      toast.error(failedRequestTitle(e, filename !== undefined), {
        description: e instanceof Error ? e.message : "Please try again.",
      });
    } finally {
      if (sequence.current === id) {
        starting.current = false;
        setChecking(false);
      }
    }
  };
  const current = known?.asked === resolvePlan ? known.plan : undefined;
  return {
    checking,
    plan: current && current.plan,
    /** The build the plan is for; without one it is for the repository itself. */
    offer: current?.offer,
    readDensePlan: async () => (await fetchPlan(inventoryVersion, true)).plan,
    checkpointInstalled: installed?.plan === resolvePlan,
    hostNote: note?.plan === resolvePlan ? note.text : null,
    request,
    dialog: (
      <RequiredAssetsDownloadDialog
        pending={pending}
        checking={checking}
        modelLabel={modelLabel ?? repoId}
        onCancel={() => {
          ++sequence.current;
          starting.current = false;
          setChecking(false);
          setPending(null);
        }}
        onConfirm={(include, { entries, offer, engine }) => {
          if (engine && offer)
            withEngineChoice(readEngineChoices(), engineModelKey(offer.repoId, offer.filename), engine);
          enqueueHubDownload(selectDownloadEntries([...entries], include), {
            repoId,
            filename,
          });
          setPending(null);
        }}
      />
    ),
  };
}
