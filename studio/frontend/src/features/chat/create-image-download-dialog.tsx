// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { InformationCircleIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { assetLabel, formatDownloadBytes } from "@/features/hub";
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
  diffusionStagingEntries,
  needsOnlyAssets,
  stagedDownloadLabel,
} from "@/lib/diffusion-pipeline-load-target";
import {
  MODEL_LOAD_TOAST_CLASSNAMES,
  ModelLoadDescription,
} from "./components/model-load-status";
import { createMediaLoadToast } from "@/lib/media-load-toast";
import { toast } from "@/lib/toast";
import {
  useDiffusionPickToast,
  usePickToastProgress,
} from "@/lib/use-diffusion-pick-toast";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";
import { deferImageLoadToTurn, stagingBytes } from "./create-image-mode";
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
  | { status: "ready"; plan: DiffusionDownloadPlan }
  | { status: "error"; message: string };

function loadRequest(pick: CreateImagePick) {
  return {
    model_path: pick.repoId,
    model_kind: pick.kind,
    ...(pick.filename ? { gguf_filename: pick.filename } : {}),
  } as const;
}

// A load toast like the Images page's, from the parts the pick toast uses; its Cancel is Create
// image's Eject, which stops a load in flight.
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

async function loadPick(
  pick: CreateImagePick,
  plan: DiffusionDownloadPlan,
  pickToastId?: string,
): Promise<void> {
  // Recheck at download completion: the user may have switched chats or providers.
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
  if (loadOnSend) {
    useCreateImageStore.getState().setGenerator(generatorName(pick.repoId, pick.filename));
    return noLoad();
  }
  // As the Images page does: the pick's toast becomes the load's toast.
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
  // Ejected, or another model picked, while this one loaded: the newer choice wins.
  const superseded = () =>
    !useCreateImageStore.getState().enabled ||
    useCreateImageConfirmStore.getState().latest !== pick;
  try {
    await trackCreateImageLoad(() =>
      loadDiffusionModel({ ...loadRequest(pick), hf_token: hfApiToken(getHfToken()) }),
    );
    if (superseded()) return close();
    useCreateImageStore.getState().setGenerator(generatorName(pick.repoId, pick.filename));
  } catch (error) {
    if (superseded()) return close();
    fail(error instanceof Error ? error.message : String(error));
    return;
  }
  // The POST only starts the load: its failure (out of memory, say) arrives on load-progress.
  const until = Date.now() + LOAD_WATCH_MS;
  while (Date.now() < until) {
    await new Promise((resolve) => setTimeout(resolve, LOAD_POLL_MS));
    // Load progress is the server's one load, which a newer pick's load has taken over.
    if (superseded()) return close();
    let progress;
    try {
      progress = await getDiffusionLoadProgress();
    } catch {
      continue;
    }
    if (progress.phase === "error") {
      fail(progress.error ?? "The image model failed to load.");
      return;
    }
    if (progress.phase === "ready" || progress.phase === null) return close();
    loadToast.update({ name: pick.name, progress });
  }
  close();
}

/** Mounted once, in the root layout. */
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
    planned && planned.pick === pending ? planned.plan : { status: "loading" };
  const pickToast = useDiffusionPickToast();
  const staged = useRef<{
    pick: CreateImagePick;
    plan: DiffusionDownloadPlan;
    toastId: string | undefined;
  } | null>(null);

  const { stage, progress } = useStagedDownload({
    scopeId: "diffusion",
    onReady: () => {
      const done = staged.current;
      staged.current = null;
      if (!done) return;
      // Ejected, or another model picked, while it downloaded.
      if (
        !useCreateImageStore.getState().enabled ||
        useCreateImageConfirmStore.getState().latest !== done.pick
      ) {
        pickToast.dismiss(done.toastId);
        return;
      }
      void loadPick(done.pick, done.plan, pickToast.take(done.toastId));
    },
    onCancelled: () => {
      const done = staged.current;
      staged.current = null;
      pickToast.dismiss(done?.toastId);
    },
  });
  usePickToastProgress(pickToast, progress);

  // The pick's "Preparing download" toast while its plan is read, as on the Images page; a running
  // download keeps its own toast.
  const preparing = useRef<string | undefined>(undefined);
  useEffect(() => {
    if (!pending) return;
    let live = true;
    if (!staged.current) preparing.current = pickToast.show(pending.name);
    getDiffusionDownloadPlan({
      ...loadRequest(pending),
      hf_token: hfApiToken(getHfToken()),
    }).then(
      (next) =>
        live &&
        setPlanned({ pick: pending, plan: { status: "ready", plan: next } }),
      (error: unknown) =>
        live &&
        setPlanned({
          pick: pending,
          plan: {
            status: "error",
            message: error instanceof Error ? error.message : String(error),
          },
        }),
    );
    return () => {
      live = false;
    };
  }, [pending, pickToast]);

  const entries =
    pending && plan.status === "ready"
      ? diffusionStagingEntries(plan.plan.entries, pending.repoId, {
          filename: pending.filename,
        })
      : [];
  const bytes = stagingBytes(entries);
  // Older servers omit checkpoint flags. A mirror alone doesn't prove a cache hit.
  const assetsOnly =
    plan.status === "ready" &&
    !plan.plan.plan_failed &&
    !plan.plan.incompatible_reason &&
    !plan.plan.entries.some((entry) => entry.hosted_denoiser) &&
    needsOnlyAssets(plan.plan.entries);
  const sizeKnown = entries.every((entry) => entry.bytes > 0);
  const refusal =
    plan.status === "ready" ? (plan.plan.incompatible_reason ?? null) : null;
  const title = pending
    ? `${pending.name}${pending.quant ? ` (${pending.quant})` : ""}`
    : "";

  // A failed plan may leave files out: the loader would fetch them unasked.
  const unverified = plan.status === "ready" && plan.plan.plan_failed === true;
  const needsAnswer =
    plan.status === "error" ||
    (plan.status === "ready" &&
      (refusal !== null || entries.length > 0 || unverified));
  const loadsNow =
    pending !== null &&
    plan.status === "ready" &&
    !refusal &&
    !unverified &&
    entries.length === 0;
  useEffect(() => {
    if (!loadsNow || !pending) return;
    setPending(null);
    turnOnCreateImage();
    void loadPick(pending, plan.plan, pickToast.take(preparing.current));
  }, [loadsNow, pending, plan, setPending, pickToast]);
  // The dialog answers from here on, or the pick was dropped.
  useEffect(() => {
    if (pending === null || needsAnswer) pickToast.dismiss(preparing.current);
  }, [pending, needsAnswer, pickToast]);

  const confirm = () => {
    if (!pending || plan.status !== "ready" || refusal) return;
    setPending(null);
    turnOnCreateImage();
    if (entries.length === 0) {
      void loadPick(pending, plan.plan);
      return;
    }
    const name = stagedDownloadLabel(entries, pending.repoId);
    const toastId = pickToast.show(name);
    staged.current = { pick: pending, plan: plan.plan, toastId };
    pickToast.setPhase(toastId, "downloading", stage(entries), name);
  };

  return (
    <Dialog
      open={pending !== null && needsAnswer}
      onOpenChange={(open) => {
        if (!open) setPending(null);
      }}
    >
      <DialogContent showCloseButton={false}>
        <DialogHeader>
          <DialogTitle className="break-words">
            {plan.status === "ready" && entries.length === 0 && !refusal
              ? `Load ${title}?`
              : assetsOnly
                ? `Download required files for ${title}?`
                : `Download ${title}?`}
          </DialogTitle>
          <DialogDescription className="break-words">
            {plan.status === "loading"
              ? "Checking the download…"
              : plan.status === "error"
                ? `Couldn't check the download: ${plan.message}`
                : refusal
                  ? refusal
                  : unverified
                    ? "Some files could not be checked. More files may download when the model loads."
                    : assetsOnly
                      ? "The model file is already on this device. These additional files are needed to create images."
                      : "Unsloth needs these files to create images."}
            {!refusal && entries.length > 0 && (
              <span className="mt-2 block max-h-40 overflow-auto">
                {entries.map((entry) => (
                  <span className="flex justify-between gap-3" key={entry.repoId}>
                    <span title={entry.repoId}>
                      {entry.checkpoint ? "Model files" : assetLabel(entry, "Required files")}
                    </span>
                    <span className="shrink-0">{formatDownloadBytes(entry.bytes)}</span>
                  </span>
                ))}
              </span>
            )}
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          <Button
            type="button"
            variant="muted"
            className="gap-1.5 !pl-2.5 sm:mr-auto"
            title="Open this model's page in the Model hub: its card, files, sizes and whether it fits"
            onClick={() => {
              if (!pending) return;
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
          <DialogClose className="px-3 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground">
            Cancel
          </DialogClose>
          <Button
            variant="dark"
            disabled={plan.status !== "ready" || refusal !== null}
            onClick={(event) => {
              event.preventDefault();
              confirm();
            }}
          >
            {plan.status === "ready" && entries.length === 0
              ? "Load"
              : `Download${sizeKnown && bytes > 0 && !unverified ? ` ${formatDownloadBytes(bytes)}` : ""}`}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
