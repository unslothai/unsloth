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
import { formatBytes } from "@/features/hub";
import { useStagedDownload } from "@/features/hub/download-manager";
import { getHfToken, hfApiToken } from "@/features/hub/stores/hf-token-store";
import {
  type DiffusionDownloadPlan,
  getDiffusionDownloadPlan,
  loadDiffusionModel,
} from "@/features/images/api";
import {
  diffusionStagingEntries,
  stagedDownloadRepoId,
} from "@/lib/diffusion-pipeline-load-target";
import { toast } from "@/lib/toast";
import {
  useDiffusionPickToast,
  usePickToastProgress,
} from "@/lib/use-diffusion-pick-toast";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";
import { stagingBytes } from "./create-image-mode";
import {
  type CreateImagePick,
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

async function loadPick(pick: CreateImagePick): Promise<void> {
  try {
    // The load notice shows its own progress.
    await loadDiffusionModel(loadRequest(pick));
  } catch (error) {
    toast.error(`Couldn't load ${pick.name}`, {
      description: error instanceof Error ? error.message : String(error),
    });
  }
}

let mounted = 0;

/** Asks before a picked image model downloads (with its size) or loads, then downloads it with the
 *  Images page's progress toast and loads it. Kept beside the composer, not in the panel, so the
 *  download outlives the panel; one copy acts when two composers are mounted. */
export function CreateImageDownloads() {
  const [primary] = useState(() => mounted++ === 0);
  useEffect(
    () => () => {
      mounted -= 1;
    },
    [],
  );
  return primary ? <DownloadsInner /> : null;
}

function DownloadsInner() {
  const navigate = useNavigate();
  const pending = useCreateImageConfirmStore((s) => s.pending);
  const setPending = useCreateImageConfirmStore((s) => s.setPending);
  // Keyed to its pick, so a new pick never reads the previous pick's plan.
  const [planned, setPlanned] = useState<{
    pick: CreateImagePick;
    plan: PlanState;
  } | null>(null);
  const plan: PlanState =
    planned && planned.pick === pending ? planned.plan : { status: "loading" };
  const pickToast = useDiffusionPickToast();
  // The pick whose download is running, loaded when it completes.
  const staged = useRef<{
    pick: CreateImagePick;
    toastId: string | undefined;
  } | null>(null);

  const { stage, progress } = useStagedDownload({
    scopeId: "diffusion",
    onReady: () => {
      const done = staged.current;
      staged.current = null;
      if (!done) return;
      pickToast.dismiss(done.toastId);
      void loadPick(done.pick);
    },
    onCancelled: () => {
      const done = staged.current;
      staged.current = null;
      pickToast.dismiss(done?.toastId);
    },
  });
  usePickToastProgress(pickToast, progress);

  useEffect(() => {
    if (!pending) return;
    let live = true;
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
  }, [pending]);

  const entries =
    pending && plan.status === "ready"
      ? diffusionStagingEntries(plan.plan.entries, pending.repoId, {
          filename: pending.filename,
        })
      : [];
  const bytes = stagingBytes(entries);
  const refusal =
    plan.status === "ready" ? (plan.plan.incompatible_reason ?? null) : null;
  const title = pending
    ? `${pending.name}${pending.quant ? ` (${pending.quant})` : ""}`
    : "";

  // Nothing to download: load at once, no question to ask.
  const needsAnswer =
    plan.status === "error" ||
    (plan.status === "ready" && (refusal !== null || entries.length > 0));
  const loadsNow =
    pending !== null &&
    plan.status === "ready" &&
    !refusal &&
    entries.length === 0;
  useEffect(() => {
    if (!loadsNow || !pending) return;
    setPending(null);
    useCreateImageStore.getState().setEnabled(true);
    void loadPick(pending);
  }, [loadsNow, pending, setPending]);

  const confirm = () => {
    if (!pending || plan.status !== "ready" || refusal) return;
    setPending(null);
    useCreateImageStore.getState().setEnabled(true);
    if (entries.length === 0) {
      void loadPick(pending);
      return;
    }
    const name = stagedDownloadRepoId(entries, pending.repoId);
    const toastId = pickToast.show(name);
    staged.current = { pick: pending, toastId };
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
              : `Download ${title}?`}
          </DialogTitle>
          <DialogDescription className="break-words">
            {plan.status === "loading"
              ? "Checking the download…"
              : plan.status === "error"
                ? `Couldn't check the download: ${plan.message}`
                : refusal
                  ? refusal
                  : entries.length === 0
                    ? "Already on this device."
                    : `${formatBytes(bytes)}${entries.length > 1 ? ", with the encoders it needs" : ""}. It loads once downloaded.`}
          </DialogDescription>
        </DialogHeader>
        <DialogFooter>
          {/* The model's Hub page, where its files, card and quantizations are; the dialog closes. */}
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
          {/* Plain text: a second filled button would compete with Download. */}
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
              : `Download${bytes > 0 ? ` ${formatBytes(bytes)}` : ""}`}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
