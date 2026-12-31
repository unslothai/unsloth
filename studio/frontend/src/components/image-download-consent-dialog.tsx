// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { assetLabel, formatDownloadBytes } from "@/features/hub";
import { currentMediaCatalog } from "@/features/media-catalog/catalog-store";
import { licenseNoteFor } from "@/features/media-catalog/starter-choice";
import {
  canChooseImageEncoder,
  type diffusionStagingEntries,
  isInt8EncoderUpgrade,
  needsOnlyAssets,
} from "@/lib/diffusion-pipeline-load-target";
import { saysPyTorchIsMissing, upgradeAction } from "@/lib/full-install-prompt";
import { type ReactNode, useId, useState } from "react";
import type { DiffusionDownloadPlan } from "@/features/images";

export type ImageDownloadPlan = {
  plan: DiffusionDownloadPlan;
  entries: ReturnType<typeof diffusionStagingEntries>;
};
export type ImageDownloadChoice = ImageDownloadPlan & { upgrade: boolean };

export type ImageDownloadRequest = ImageDownloadPlan & {
  model: string;
  repoId?: string;
  noun?: "images" | "videos";
  getUpgrade?: () => Promise<ImageDownloadPlan>;
};

type UpgradeState =
  | { status: "checking" }
  | { status: "unavailable" }
  | { status: "ready"; result: ImageDownloadPlan };

function downloadSize(entries: ImageDownloadPlan["entries"]): string | null {
  if (entries.length === 0 || entries.some((entry) => !(entry.bytes > 0))) {
    return null;
  }
  return formatDownloadBytes(
    entries.reduce((sum, entry) => sum + entry.bytes, 0),
  );
}

function DownloadHeading({
  model,
  noun = "images",
  plan,
  cached,
  offer,
  blocked,
}: Pick<ImageDownloadRequest, "model" | "noun" | "plan"> & {
  cached: boolean;
  offer: boolean;
  blocked: boolean;
}) {
  return (
    <DialogHeader>
      <DialogTitle className="break-words">
        {blocked
          ? "Can't confirm this download"
          : offer
            ? "Choose a text encoder"
            : cached
              ? "Download required files?"
              : "Download model files?"}
      </DialogTitle>
      <DialogDescription className="break-words">
        {blocked
          ? plan.incompatible_reason ||
            "Some required files could not be checked. Try again before downloading."
          : offer
            ? model
            : cached
              ? `${model} is already on this device. These additional files are needed to create ${noun}.`
              : `Unsloth needs these files to create ${noun} with ${model}.`}
      </DialogDescription>
    </DialogHeader>
  );
}

function EncoderOptions({
  hasDownloads,
  upgrade,
  onSelect,
}: {
  hasDownloads: boolean;
  upgrade: boolean;
  onSelect: (upgrade: boolean) => void;
}) {
  const radioName = useId();
  return (
    <fieldset className="grid min-w-0 gap-2.5">
      <legend className="sr-only">Text encoder</legend>
      {([false, true] as const).map((isInt8) => (
        <label
          key={String(isInt8)}
          className="flex cursor-pointer items-start gap-3 rounded-2xl border border-border p-3.5 has-checked:border-primary has-checked:bg-primary/5 has-focus-visible:ring-2 has-focus-visible:ring-ring"
        >
          <input
            type="radio"
            name={radioName}
            className="mt-0.5 size-4 shrink-0 cursor-pointer appearance-none rounded-full border border-muted-foreground/60 outline-none checked:border-[5px] checked:border-primary forced-colors:appearance-auto"
            checked={upgrade === isInt8}
            onChange={() => onSelect(isInt8)}
          />
          <span className="grid min-w-0 flex-1 gap-1">
            <span className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-1 font-medium">
              {isInt8
                ? "Download recommended encoder"
                : hasDownloads
                  ? "Use existing FP8 encoder"
                  : "Use existing files"}
              <span className="text-xs font-medium tabular-nums text-muted-foreground">
                {isInt8 ? "INT8" : "FP8"}
              </span>
            </span>
            <span className="text-sm text-muted-foreground">
              {isInt8
                ? "Improves text in images. About 9.3 GB to download."
                : hasDownloads
                  ? "Your encoder is already on this device."
                  : "Your encoder is ready. No download needed."}
            </span>
          </span>
        </label>
      ))}
    </fieldset>
  );
}

function DownloadSummary({
  files,
  canConfirm,
  lookup,
}: {
  files: ImageDownloadPlan["entries"];
  canConfirm: boolean;
  lookup: UpgradeState | null;
}) {
  return (
    <div aria-live="polite" className="grid gap-1.5 empty:hidden">
      {canConfirm && files.length === 0 && (
        <div className="flex justify-between text-sm">
          <span>Download size</span>
          <span className="tabular-nums">0 B</span>
        </div>
      )}
      {lookup?.status === "checking" && <p>Checking download size…</p>}
      {lookup?.status === "unavailable" && (
        <p role="alert">
          The INT8 download could not be verified. You can still use FP8.
        </p>
      )}
      {canConfirm &&
        files.map((entry) => (
          <div
            className="flex justify-between gap-3 text-sm"
            key={entry.repoId}
          >
            <span title={entry.repoId}>
              {entry.checkpoint
                ? "Model files"
                : assetLabel(entry, "Required files")}
            </span>
            <span className="shrink-0 tabular-nums">
              {formatDownloadBytes(entry.bytes)}
            </span>
          </div>
        ))}
    </div>
  );
}

export function ImageDownloadConsentDialog({
  model,
  repoId = model,
  noun,
  plan,
  entries,
  getUpgrade,
  onResolve,
  details,
}: ImageDownloadRequest & {
  onResolve: (choice: ImageDownloadChoice | null) => void;
  details?: ReactNode;
}) {
  const [upgrade, setUpgrade] = useState(false);
  const [lookup, setLookup] = useState<UpgradeState | null>(null);
  const offer = !!getUpgrade && canChooseImageEncoder(plan);
  const selected = upgrade
    ? lookup?.status === "ready"
      ? lookup.result
      : null
    : { plan, entries };
  const blocked = !!plan.incompatible_reason || !!plan.plan_failed;
  const files = selected?.entries ?? [];
  const size = downloadSize(files);
  const cached =
    !blocked &&
    needsOnlyAssets(plan.entries) &&
    !entries.some((e) => e.hostedDenoiser);
  const canConfirm = !blocked && !!selected;
  const fullInstall = saysPyTorchIsMissing(plan.incompatible_reason) ? upgradeAction(undefined, false) : undefined;
  const license = blocked ? null : licenseNoteFor(repoId, currentMediaCatalog());

  async function checkUpgrade() {
    if (!getUpgrade) {
      return;
    }
    setUpgrade(true);
    if (lookup && lookup.status !== "unavailable") {
      return;
    }
    setLookup({ status: "checking" });
    try {
      const result = await getUpgrade();
      if (isInt8EncoderUpgrade(result.plan, result.entries)) {
        setLookup({ status: "ready", result });
        return;
      }
    } catch {
      // A failed optional lookup must leave the original verified plan usable.
    }
    setLookup({ status: "unavailable" });
  }

  return (
    <Dialog
      open={true}
      onOpenChange={(open) => {
        if (!open) {
          onResolve(null);
        }
      }}
    >
      <DialogContent
        showCloseButton={false}
        className="gap-5 max-sm:content-start sm:max-w-lg"
      >
        <DownloadHeading
          model={model}
          noun={noun}
          plan={plan}
          cached={cached}
          offer={offer}
          blocked={blocked}
        />
        {offer && (
          <EncoderOptions
            hasDownloads={entries.length > 0}
            upgrade={upgrade}
            onSelect={(int8) => (int8 ? checkUpgrade() : setUpgrade(false))}
          />
        )}
        <DownloadSummary
          files={files}
          canConfirm={canConfirm}
          lookup={upgrade ? lookup : null}
        />
        {license && (
          <p className="text-sm">
            <span className="font-medium">License:</span> {license}
          </p>
        )}
        <DialogFooter className="flex-wrap gap-y-2">
          {details}
          <DialogClose className="px-3 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground">
            Cancel
          </DialogClose>
          {fullInstall && (
            <Button
              type="button"
              variant="dark"
              onClick={() => {
                onResolve(null);
                fullInstall.onClick();
              }}
            >
              {fullInstall.label}
            </Button>
          )}
          {!blocked && (
            <Button
              type="button"
              variant="dark"
              disabled={!canConfirm}
              onClick={() => {
                if (selected && canConfirm) {
                  onResolve({ ...selected, upgrade });
                }
              }}
            >
              {selected && files.length === 0
                ? "Use existing files"
                : `Download${size ? ` ${size}` : ""}`}
            </Button>
          )}
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
