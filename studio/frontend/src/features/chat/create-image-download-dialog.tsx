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
  getDiffusionDownloadPlan,
  getDiffusionLoadProgress,
  getDiffusionStatus,
  loadDiffusionModel,
} from "@/features/images/api";
import {
  canChooseImageEncoder,
  diffusionStagingEntries,
  stagedDownloadLabel,
} from "@/lib/diffusion-pipeline-load-target";
import { toast } from "@/lib/toast";
import {
  useDiffusionPickToast,
  usePickToastProgress,
} from "@/lib/use-diffusion-pick-toast";
import { useNavigate } from "@tanstack/react-router";
import { useEffect, useRef, useState } from "react";
import { deferImageLoadToTurn } from "./create-image-mode";
import { localCreateImageSwapAllowed, trackCreateImageLoad } from "./create-image-ready";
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

const LOADING_PLAN: PlanState = { status: "loading" };

function loadRequest(pick: CreateImagePick) {
  return {
    model_path: pick.repoId,
    model_kind: pick.kind,
    ...(pick.filename ? { gguf_filename: pick.filename } : {}),
  } as const;
}

const LOAD_POLL_MS = 1500;
const LOAD_WATCH_MS = 30 * 60 * 1000;

type ChosenEncoder = "fp8" | "int8" | undefined;

async function loadPick(
  pick: CreateImagePick,
  plan: DiffusionDownloadPlan,
  encoder?: ChosenEncoder,
): Promise<void> {
  const wasEnabled = useCreateImageStore.getState().enabled;
  if (!wasEnabled) useCreateImageStore.getState().setEnabled(true);
  // Recheck at download completion: the user may have switched chats or providers.
  const status = await getDiffusionStatus(undefined, { explicitImage: true }).catch(() => null);
  if (!useCreateImageStore.getState().enabled) return;
  if (useCreateImageConfirmStore.getState().latest !== pick) return;
  const loadOnSend = deferImageLoadToTurn(
    useChatRuntimeStore.getState().params.checkpoint,
    !!pick.replacingImage,
    localCreateImageSwapAllowed(),
    status?.chat_swap_available,
    plan,
  );
  if (loadOnSend) {
    useCreateImageStore.getState().setGenerator(generatorName(pick.repoId, pick.filename));
    return;
  }
  const fail = (message: string) =>
    toast.error(`Couldn't load ${pick.name}`, { description: message });
  try {
    await trackCreateImageLoad(() =>
      loadDiffusionModel({
        ...loadRequest(pick),
        hf_token: hfApiToken(getHfToken()),
        // The approved plan has finished. Missing files now require a fresh choice.
        local_files_only: true,
        planned_te_bf16_auto: plan.planned_te_bf16_auto,
        ...(encoder && {
          text_encoder_quant: encoder,
          require_cached_text_encoder: encoder,
        }),
      }),
    );
    if (useCreateImageConfirmStore.getState().latest !== pick) return;
    useCreateImageStore.getState().setGenerator(generatorName(pick.repoId, pick.filename));
  } catch (error) {
    if (!useCreateImageStore.getState().enabled) return;
    if (useCreateImageConfirmStore.getState().latest !== pick) return;
    if (!wasEnabled) useCreateImageStore.getState().setEnabled(false);
    fail(error instanceof Error ? error.message : String(error));
    return;
  }
  // The POST only starts the load: its failure (out of memory, say) arrives on load-progress.
  const until = Date.now() + LOAD_WATCH_MS;
  while (Date.now() < until) {
    await new Promise((resolve) => setTimeout(resolve, LOAD_POLL_MS));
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
    if (progress.phase === "ready" || progress.phase === null) return;
  }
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
    planned && planned.pick === pending ? planned.plan : LOADING_PLAN;
  const pickToast = useDiffusionPickToast();
  const staged = useRef<{
    pick: CreateImagePick;
    plan: DiffusionDownloadPlan;
    toastId: string | undefined;
    encoder: ChosenEncoder;
    wasEnabled: boolean;
  } | null>(null);

  const { stage, progress } = useStagedDownload({
    scopeId: "diffusion",
    onReady: () => {
      const done = staged.current;
      staged.current = null;
      if (!done) return;
      pickToast.dismiss(done.toastId);
      // Ejected, or another model picked, while it downloaded.
      if (done.wasEnabled && !useCreateImageStore.getState().enabled) return;
      if (useCreateImageConfirmStore.getState().latest !== done.pick) return;
      void loadPick(done.pick, done.plan, done.encoder);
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
  const refusal =
    plan.status === "ready" ? (plan.plan.incompatible_reason ?? null) : null;
  const unverified = plan.status === "ready" && plan.plan.plan_failed === true;
  const offer = plan.status === "ready" && canChooseImageEncoder(plan.plan);
  const loadsNow =
    pending !== null &&
    plan.status === "ready" &&
    !refusal &&
    !unverified &&
    !offer &&
    entries.length === 0;
  useEffect(() => {
    if (!loadsNow || !pending || useCreateImageConfirmStore.getState().pending !== pending) return;
    setPending(null);
    void loadPick(pending, plan.plan);
  }, [loadsNow, pending, plan, setPending]);

  if (!pending || plan.status === "loading" || loadsNow) return null;

  const confirm = (choice: ImageDownloadChoice | null) => {
    if (useCreateImageConfirmStore.getState().pending !== pending) return;
    setPending(null);
    if (!choice || plan.status !== "ready" || refusal || unverified) return;
    const { entries, upgrade } = choice;
    const encoder = upgrade ? "int8" : offer ? "fp8" : undefined;
    if (entries.length === 0) {
      void loadPick(pending, choice.plan, encoder);
      return;
    }
    // Keep the original pick identity and leave the active generator alone until staging succeeds.
    const name = stagedDownloadLabel(entries, pending.repoId);
    const toastId = pickToast.show(name);
    staged.current = {
      pick: pending,
      plan: choice.plan,
      toastId,
      encoder,
      wasEnabled: useCreateImageStore.getState().enabled,
    };
    pickToast.setPhase(toastId, "downloading", stage(entries), name);
  };

  return (
    <ImageDownloadConsentDialog
      model={`${pending.name}${pending.quant ? ` (${pending.quant})` : ""}`}
      plan={plan.status === "ready" ? plan.plan : {
        entries: [], total_bytes: 0, incompatible_reason: `Couldn't check the download. ${plan.message}`,
      }}
      entries={entries}
      getUpgrade={async () => {
        const next = await getDiffusionDownloadPlan({
          ...loadRequest(pending),
          hf_token: hfApiToken(getHfToken()),
          text_encoder_quant: "int8",
        });
        return {
          plan: next,
          entries: diffusionStagingEntries(next.entries, pending.repoId, { filename: pending.filename }),
        };
      }}
      onResolve={confirm}
      details={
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
      }
    />
  );
}
