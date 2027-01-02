// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  ImageDownloadConsentDialog,
  type ImageDownloadChoice,
} from "@/components/image-download-consent-dialog";
import { Button } from "@/components/ui/button";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useStagedDownload } from "@/features/hub/download-manager";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import {
  type DiffusionDownloadPlan,
  type DiffusionLoadProgress,
  getDiffusionDownloadPlan,
  getDiffusionLoadProgress,
  getDiffusionStatus,
  loadDiffusionModel,
} from "@/features/images/api";
import {
  type PickedEngine,
  engineModelKey,
  engineRequestField,
  readEngineChoices,
  withEngineChoice,
} from "../images/lib/engine-choice";
import {
  type DownloadOffer,
  type DownloadOffersRequest,
  type OfferPlan,
  offersInstead,
  refusalOf,
  useDownloadOffers,
} from "@/features/media-catalog";
import {
  canChooseImageEncoder,
  diffusionStagingEntries,
  needsOnlyAssets,
  stagedDownloadLabel,
} from "@/lib/diffusion-pipeline-load-target";
import {
  MODEL_LOAD_TOAST_CLASSNAMES,
  ModelLoadDescription,
} from "./components/model-load-status";
import { looksLikeLocalPath } from "@/lib/local-path";
import { createMediaLoadToast } from "@/lib/media-load-toast";
import { type PlanRefusal, planRefusal } from "@/lib/plan-refusal";
import { toast } from "@/lib/toast";
import {
  useDiffusionPickToast,
} from "@/lib/use-diffusion-pick-toast";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";
import { deferImageLoadToTurn } from "./create-image-mode";
import {
  ejectCreateImage,
  localCreateImageSwapAllowed,
  trackCreateImageLoad,
  turnOnCreateImage,
} from "./create-image-ready";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import {
  type CreateImagePick,
  generatorName,
  useCreateImageConfirmStore,
  useCreateImageStore,
} from "./stores/create-image-store";

type PlanState =
  | { status: "loading" }
  | {
      status: "ready";
      plan: DiffusionDownloadPlan;
      offers: DownloadOffersRequest | null;
      /** The build of another kind that the window opens with, where this PC refuses the picked one. */
      instead?: OfferPlan;
    }
  | { status: "error"; message: string; refusal: PlanRefusal | null };

const LOADING_PLAN: PlanState = { status: "loading" };

/** A named engine is kept for its file, as on the Images page. */
function engineOf(pick: CreateImagePick): PickedEngine | undefined {
  if (pick.kind !== "gguf") return undefined;
  return pick.engine ?? engineRequestField(readEngineChoices()[engineModelKey(pick.repoId, pick.filename)]);
}

function loadRequest(pick: CreateImagePick) {
  const engine = engineOf(pick);
  return {
    model_path: pick.repoId,
    model_kind: pick.kind,
    ...(pick.displayRepoId ? { display_repo_id: pick.displayRepoId } : {}),
    ...(pick.filename ? { gguf_filename: pick.filename } : {}),
    ...(pick.fullModel ? ({ transformer_quant: "none", text_encoder_quant: "none" } as const) : {}),
    ...(engine ? { engine } : {}),
  } as const;
}

function pickOfOffer(pick: CreateImagePick, offer: DownloadOffer, engine?: PickedEngine): CreateImagePick {
  const model = pick.name.replace(/ GGUF$| \([^)]*\)$/i, "");
  return {
    repoId: offer.repoId,
    name: offer.kind === "gguf" ? `${model} GGUF` : offer.kind === "fast_fp8" ? `${model} (${offer.title})` : model,
    kind: offer.loadKind,
    filename: offer.filename,
    quant: offer.quant,
    replacingImage: pick.replacingImage,
    fullModel: offer.precision === "none",
    engine,
  };
}

const loadToast = createMediaLoadToast<{ name: string; progress: DiffusionLoadProgress | null }>({
  toastOptions: ({ name, progress }, onCancel) => ({
    description: (
      <ModelLoadDescription
        title={`Loading ${name}…`}
        message="Loading the model."
        progressPercent={progress?.bytes_total ? progress.fraction * 100 : null}
        progressLabel={null}
      />
    ),
    duration: Infinity,
    closeButton: true,
    cancel: { label: "Cancel", onClick: onCancel },
    classNames: MODEL_LOAD_TOAST_CLASSNAMES,
  }),
  onClosedChange: () => undefined,
});
let loadToastPick: CreateImagePick | null = null;
loadToast.setCancel(() => void ejectCreateImage());

const LOAD_POLL_MS = 1500;
const LOAD_WATCH_MS = 30 * 60 * 1000;

type ChosenEncoder = "fp8" | "int8" | undefined;

async function loadPick(
  pick: CreateImagePick,
  plan: DiffusionDownloadPlan,
  encoder?: ChosenEncoder,
  pickToastId?: string,
): Promise<void> {
  const wasEnabled = useCreateImageStore.getState().enabled;
  if (!wasEnabled) turnOnCreateImage();
  // Recheck: the user may have switched chats or providers during the download.
  const status = await getDiffusionStatus(undefined, { explicitImage: true }).catch(() => null);
  // A handed-over pick toast is this load's to close when nothing loads now.
  const noLoad = () => {
    if (pickToastId !== undefined) toast.dismiss(pickToastId);
  };
  if (!useCreateImageStore.getState().enabled) return noLoad();
  if (useCreateImageConfirmStore.getState().latest !== pick) return noLoad();
  const loadOnSend = deferImageLoadToTurn(
    useChatRuntimeStore.getState().params.checkpoint,
    !!pick.replacingImage,
    localCreateImageSwapAllowed(),
    status?.chat_swap_available,
    plan,
  );
  const keepGenerator = () =>
    useCreateImageStore
      .getState()
      .setGenerator(generatorName(pick.repoId, pick.filename), null, pick.fullModel ? "full" : (engineOf(pick) ?? null));
  if (loadOnSend) {
    keepGenerator();
    return noLoad();
  }
  loadToast.open({ name: pick.name, progress: null }, pickToastId);
  loadToastPick = pick;
  // A newer pick's load reuses the toast, so an older load never closes it.
  const close = () => {
    if (loadToastPick !== pick) return;
    loadToastPick = null;
    loadToast.dismiss();
  };
  const fail = (message: string) => {
    close();
    toast.error(`Couldn't load ${pick.name}`, { description: message });
  };
  const superseded = () =>
    !useCreateImageStore.getState().enabled ||
    useCreateImageConfirmStore.getState().latest !== pick;
  try {
    await trackCreateImageLoad(() =>
      loadDiffusionModel({
        ...loadRequest(pick),
        hf_token: hfApiToken(getHfToken()),
        // The approved plan finished; missing files now need a fresh choice.
        local_files_only: true,
        planned_te_bf16_auto: plan.planned_te_bf16_auto,
        download_dir: plan.download_dir ?? "",
        ...(encoder && {
          text_encoder_quant: encoder,
          require_cached_text_encoder: encoder,
        }),
      }),
    );
    if (superseded()) return close();
    keepGenerator();
  } catch (error) {
    if (superseded()) return close();
    if (!wasEnabled) useCreateImageStore.getState().setEnabled(false);
    fail(error instanceof Error ? error.message : String(error));
    return;
  }
  // The POST only starts the load; failures such as OOM arrive on load-progress.
  const until = Date.now() + LOAD_WATCH_MS;
  while (Date.now() < until) {
    await new Promise((resolve) => setTimeout(resolve, LOAD_POLL_MS));
    // The server has one load, which a newer pick's load takes over.
    if (superseded()) return close();
    let progress;
    try {
      progress = await getDiffusionLoadProgress();
    } catch {
      continue;
    }
    if (superseded()) return close();
    if (progress.phase === "error") {
      fail(progress.error ?? "The image model failed to load.");
      return;
    }
    if (progress.phase === "ready" || progress.phase === null) return close();
    loadToast.update({ name: pick.name, progress });
  }
  close();
}

export function CreateImageDownloads() {
  const navigate = useNavigate();
  const pending = useCreateImageConfirmStore((s) => s.pending);
  const setPending = useCreateImageConfirmStore((s) => s.setPending);
  const [planned, setPlanned] = useState<{
    pick: CreateImagePick;
    plan: PlanState;
  } | null>(null);
  // Keyed to its pick, so a new pick never reads the last pick's plan.
  const plan: PlanState =
    planned && planned.pick === pending ? planned.plan : LOADING_PLAN;
  const pickToast = useDiffusionPickToast();
  const offersOf = useDownloadOffers("image");
  const staged = useRef<{
    pick: CreateImagePick;
    plan: DiffusionDownloadPlan;
    toastId: string | undefined;
    encoder: ChosenEncoder;
    wasEnabled: boolean;
  } | null>(null);

  const { stage } = useStagedDownload({
    scopeId: "diffusion",
    onReady: () => {
      const done = staged.current;
      staged.current = null;
      if (!done) return;
      if (
        (done.wasEnabled && !useCreateImageStore.getState().enabled) ||
        useCreateImageConfirmStore.getState().latest !== done.pick
      ) {
        pickToast.dismiss(done.toastId);
        return;
      }
      void loadPick(done.pick, done.plan, done.encoder, pickToast.take(done.toastId));
    },
    onCancelled: () => {
      const done = staged.current;
      staged.current = null;
      pickToast.dismiss(done?.toastId);
    },
  });

  const preparing = useRef<string | undefined>(undefined);
  useEffect(() => {
    if (!pending) return;
    let live = true;
    let thrown: unknown;
    if (!staged.current) preparing.current = pickToast.show(pending.name);
    Promise.all([
      getDiffusionDownloadPlan({
        ...loadRequest(pending),
        hf_token: hfApiToken(getHfToken()),
      }).catch((error: unknown) => {
        const refusal = refusalOf(error);
        if (!refusal) throw error;
        thrown = error;
        return refusal.plan;
      }),
      offersOf(pending, async (build, engine) => {
        const next = await getDiffusionDownloadPlan({
          ...loadRequest(pickOfOffer(pending, build, engine)),
          hf_token: hfApiToken(getHfToken()),
        });
        return { plan: next, entries: diffusionStagingEntries(next.entries, build.repoId, build) };
      }),
    ]).then(async ([next, offers]): Promise<PlanState> => {
      const listed = !pending.displayRepoId && !looksLikeLocalPath(pending.repoId);
      const instead = next.incompatible_reason && listed && live
        ? await offersInstead({ plan: next, entries: diffusionStagingEntries(next.entries, pending.repoId, pending) }, offers)
        : null;
      if (instead) return { status: "ready", plan: instead.known.plan, offers: instead.offers, instead: instead.known };
      if (thrown) throw thrown;
      return { status: "ready", plan: next, offers };
    }).then(
      (plan) => live && setPlanned({ pick: pending, plan }),
      (error: unknown) =>
        live &&
        setPlanned({
          pick: pending,
          plan: {
            status: "error",
            message: error instanceof Error ? error.message : String(error),
            refusal: planRefusal(error),
          },
        }),
    );
    return () => {
      live = false;
    };
  }, [pending, pickToast, offersOf]);

  const instead = plan.status === "ready" ? plan.instead : undefined;
  const entries = instead
    ? instead.entries
    : pending && plan.status === "ready"
      ? diffusionStagingEntries(plan.plan.entries, pending.repoId, {
          filename: pending.filename,
          displayRepoId: pending.displayRepoId,
        })
      : [];
  const refusal =
    plan.status === "ready" ? (plan.plan.incompatible_reason ?? null) : null;
  const unverified = plan.status === "ready" && plan.plan.plan_failed === true;
  const offer = !instead && plan.status === "ready" && canChooseImageEncoder(plan.plan);
  const loadsNow =
    pending !== null &&
    plan.status === "ready" &&
    !instead &&
    !refusal &&
    !unverified &&
    !offer &&
    entries.length === 0;
  useEffect(() => {
    if (!loadsNow || !pending || useCreateImageConfirmStore.getState().pending !== pending) return;
    setPending(null);
    void loadPick(pending, plan.plan, undefined, pickToast.take(preparing.current));
  }, [loadsNow, pending, plan, setPending, pickToast]);
  const needsAnswer = plan.status !== "loading" && !loadsNow;
  useEffect(() => {
    if (pending === null || needsAnswer) pickToast.dismiss(preparing.current);
  }, [pending, needsAnswer, pickToast]);

  if (!pending || plan.status === "loading" || loadsNow) return null;

  const companionsOnly = needsOnlyAssets(entries) && !entries.some((e) => e.hostedDenoiser);
  const offers = plan.status !== "ready" || (!instead &&
    (offer || companionsOnly || !entries.length || pending.displayRepoId || looksLikeLocalPath(pending.repoId)))
    ? null
    : plan.offers;

  const confirm = (choice: ImageDownloadChoice | null) => {
    if (useCreateImageConfirmStore.getState().pending !== pending) return;
    setPending(null);
    if (!choice || plan.status !== "ready" || refusal || unverified) return;
    const { entries, upgrade } = choice;
    const encoder = upgrade ? "int8" : offer ? "fp8" : undefined;
    const taken = offers && choice.offer && (instead || choice.engine || choice.offer.kind !== offers.picked)
      ? pickOfOffer(pending, choice.offer, choice.engine)
      : pending;
    if (taken !== pending) useCreateImageConfirmStore.setState({ latest: taken });
    if (taken.engine) withEngineChoice(readEngineChoices(), engineModelKey(taken.repoId, taken.filename), taken.engine);
    if (entries.length === 0) {
      void loadPick(taken, choice.plan, encoder);
      return;
    }
    // Keep the pick's identity and leave the active generator alone until staging succeeds.
    const name = stagedDownloadLabel(entries, taken.repoId);
    const toastId = pickToast.show(name);
    staged.current = {
      pick: taken,
      plan: choice.plan,
      toastId,
      encoder,
      wasEnabled: useCreateImageStore.getState().enabled,
    };
    stage(entries);
    pickToast.setPhase(toastId, "downloading", name);
  };

  return (
    <ImageDownloadConsentDialog
      repoId={pending.repoId}
      model={`${pending.name}${pending.quant ? ` (${pending.quant})` : ""}`}
      pickedFile={pending.filename !== undefined}
      plan={plan.status === "ready" ? plan.plan : { entries: [], total_bytes: 0, ...plan.refusal }}
      checkError={plan.status === "error" && !plan.refusal ? `Couldn't check the download. ${plan.message}` : undefined}
      entries={entries}
      offers={offers}
      getUpgrade={instead ? undefined : async () => {
        const next = await getDiffusionDownloadPlan({
          ...loadRequest(pending),
          hf_token: hfApiToken(getHfToken()),
          text_encoder_quant: "int8",
        });
        return {
          plan: next,
          entries: diffusionStagingEntries(next.entries, pending.repoId, {
            filename: pending.filename,
            displayRepoId: pending.displayRepoId,
          }),
        };
      }}
      onResolve={confirm}
      details={looksLikeLocalPath(pending.repoId) ? undefined : (
        <Button
          type="button"
          variant="muted"
          className="gap-1.5 !pl-2.5 sm:mr-auto"
          title="Open this model's page in the Model hub: its card, files, sizes and whether it fits"
          onClick={() => {
            setPending(null);
            void navigate({
              to: "/hub",
              search: {
                tab: "discover",
                kind: "models",
                model: pending.repoId,
                ...(pending.filename ? { file: pending.filename } : {}),
              },
            });
          }}
        >
          <HugeiconsIcon
            data-icon="inline-start"
            icon={InformationCircleIcon}
            strokeWidth={1.75}
            className="size-4"
          />
          View model details
        </Button>
      )}
    />
  );
}
