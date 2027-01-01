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
import { assetLabel, formatDownloadBytes, sharedFilesNote } from "@/features/hub";
import {
  type DownloadOffersRequest,
  type OfferPlan,
  type PickedEngine,
  planSize,
  useOfferPlans,
} from "@/features/media-catalog";
import { currentMediaCatalog } from "@/features/media-catalog/catalog-store";
import { licenseNoteFor } from "@/features/media-catalog/starter-choice";
import {
  canChooseImageEncoder,
  isInt8EncoderUpgrade,
  needsOnlyAssets,
} from "@/lib/diffusion-pipeline-load-target";
import { saysPyTorchIsMissing, upgradeAction } from "@/lib/full-install-prompt";
import { refusalTitle } from "@/lib/plan-refusal";
import { type ReactNode, useId, useState } from "react";
import { DownloadOffers, RadioOption } from "./download-offers";

export type ImageDownloadPlan = OfferPlan;
export type ImageDownloadChoice = ImageDownloadPlan & {
  upgrade: boolean;
  /** Set only when the engine Auto did not take was chosen. */
  engine?: PickedEngine;
};

export type ImageDownloadRequest = ImageDownloadPlan & {
  model: string;
  repoId?: string;
  noun?: "images" | "videos";
  getUpgrade?: () => Promise<ImageDownloadPlan>;
  /** The builds of the model for this PC; without one the window shows the picked files only. */
  offers?: DownloadOffersRequest | null;
};

type UpgradeState =
  | { status: "checking" }
  | { status: "unavailable" }
  | { status: "ready"; result: ImageDownloadPlan };

function DownloadHeading({
  model,
  noun = "images",
  plan,
  cached,
  offer,
  listed,
  blocked,
  pickedFile,
  checkError,
}: Pick<ImageDownloadRequest, "model" | "noun" | "plan"> & {
  cached: boolean;
  offer: boolean;
  listed: boolean;
  blocked: boolean;
  pickedFile: boolean;
  checkError?: string;
}) {
  return (
    <DialogHeader>
      <DialogTitle className="break-words">
        {plan.incompatible_reason
          ? refusalTitle(plan, pickedFile)
          : blocked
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
            checkError ||
            "Some required files could not be checked. Try again before downloading."
          : offer || listed
            ? listed ? model.replace(/^[^/]+\//, "").replace(/[- ]GGUF(?: \([^)]*\))?$/i, "") : model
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
        <RadioOption
          key={String(isInt8)}
          name={radioName}
          checked={upgrade === isInt8}
          onSelect={() => onSelect(isInt8)}
          title={
            isInt8
              ? "Download recommended encoder"
              : hasDownloads
                ? "Use existing FP8 encoder"
                : "Use existing files"
          }
          detail={isInt8 ? "INT8" : "FP8"}
        >
          {isInt8
            ? "Improves text in images. About 9.3 GB to download."
            : hasDownloads
              ? "Your encoder is already on this device."
              : "Your encoder is ready. No download needed."}
        </RadioOption>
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
  offers: offersRequest,
  onResolve,
  details,
  pickedFile = false,
  checkError,
}: ImageDownloadRequest & {
  onResolve: (choice: ImageDownloadChoice | null) => void;
  details?: ReactNode;
  /** The user picked one file of the model, so a refusal is about that file. */
  pickedFile?: boolean;
  /** Set when the plan could not be read at all. */
  checkError?: string;
}) {
  const [upgrade, setUpgrade] = useState(false);
  const [lookup, setLookup] = useState<UpgradeState | null>(null);
  const offer = !!getUpgrade && canChooseImageEncoder(plan);
  const blocked = !!plan.incompatible_reason || !!plan.plan_failed || !!checkError;
  const offers = !offer && !blocked && offersRequest?.offers.length ? offersRequest : null;
  const builds = useOfferPlans(offers, { plan, entries });
  const selected = upgrade
    ? lookup?.status === "ready"
      ? lookup.result
      : null
    : offers
      ? builds.plan
      : { plan, entries };
  const files = selected?.entries ?? [];
  const size = selected && planSize(selected);
  const shared = sharedFilesNote(files);
  const cached =
    !blocked &&
    needsOnlyAssets(plan.entries) &&
    !entries.some((e) => e.hostedDenoiser);
  const canConfirm = !blocked && !!selected;
  const fullInstall = saysPyTorchIsMissing(plan.incompatible_reason) ? upgradeAction(undefined, false) : undefined;
  const folder = canConfirm && selected.entries.length > 0 ? selected.plan.download_dir : null;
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
          listed={offers !== null}
          blocked={blocked}
          pickedFile={pickedFile}
          checkError={checkError}
        />
        {offer && (
          <EncoderOptions
            hasDownloads={entries.length > 0}
            upgrade={upgrade}
            onSelect={(int8) => (int8 ? checkUpgrade() : setUpgrade(false))}
          />
        )}
        {offers && <DownloadOffers offers={offers.offers} state={builds} />}
        {!offers && (
          <DownloadSummary
            files={files}
            canConfirm={canConfirm}
            lookup={upgrade ? lookup : null}
          />
        )}
        {canConfirm && shared && <p className="text-sm">{shared}</p>}
        {canConfirm && selected.plan.folder_notice && (
          <p className="text-sm [overflow-wrap:anywhere]">{selected.plan.folder_notice}</p>
        )}
        {folder && (
          <p className="text-sm [overflow-wrap:anywhere]">
            <span className="font-medium">Saved to:</span> {folder}
          </p>
        )}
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
                  onResolve({
                    ...selected,
                    upgrade,
                    offer: builds.offer ?? undefined,
                    engine: builds.engine,
                  });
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
