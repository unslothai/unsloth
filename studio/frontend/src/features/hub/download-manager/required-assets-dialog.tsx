// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useId, useState } from "react";
import { Checkbox as CheckboxPrimitive } from "radix-ui";
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "@/components/ui/alert-dialog";
import { DownloadOffers } from "@/components/download-offers";
import { Spinner } from "@/components/ui/spinner";
import {
  type DownloadOffersRequest,
  type OfferPlan,
  type PickedEngine,
  useOfferPlans,
} from "@/features/media-catalog";
import { cn } from "@/lib/utils";
import {
  additionalAssetDownloads,
  assetLabel,
  downloadBytes,
  formatDownloadBytes,
  sharedFilesNote,
} from "./required-assets";

export interface PendingAssetsDownload extends OfferPlan {
  offers: DownloadOffersRequest | null;
}

export interface ConfirmedAssetsDownload extends Pick<OfferPlan, "entries" | "offer"> {
  /** Set only when the engine Auto did not take was chosen. */
  engine?: PickedEngine;
}

interface AssetsDownloadProps {
  checking?: boolean;
  pending: PendingAssetsDownload | null;
  onConfirm: (includeAssets: boolean, download: ConfirmedAssetsDownload) => void;
  modelLabel?: string;
}

export function RequiredAssetsDownloadDialog({
  onCancel,
  ...props
}: AssetsDownloadProps & { onCancel: () => void }) {
  const { checking = false, pending } = props;
  return (
    <AlertDialog
      open={checking || pending !== null}
      onOpenChange={(open) => {
        if (!open) onCancel();
      }}
    >
      {(checking || pending !== null) && (
        <AlertDialogContent className="sm:max-w-[calc(490px*var(--ui-space-scale,1))]">
          <DownloadChoice key={pending ? "files" : "checking"} {...props} />
        </AlertDialogContent>
      )}
    </AlertDialog>
  );
}

const NO_FILES: PendingAssetsDownload = { plan: { entries: [], total_bytes: 0 }, entries: [], offers: null };

function DownloadChoice({ checking = false, pending, onConfirm, modelLabel }: AssetsDownloadProps) {
  const { plan, entries: planned, offers, offer } = pending ?? NO_FILES;
  const builds = useOfferPlans(offers, { plan, entries: planned, offer });
  const entries: OfferPlan["entries"] = offers ? (builds.plan?.entries ?? []) : planned;
  // A GGUF can be downloaded alone; every other build needs all its files.
  const optional = !offers || offers.picked === "gguf";
  const [wantsAssets, setIncludeAssets] = useState(true);
  const choosable = !offers || builds.kind === "gguf";
  const includeAssets = wantsAssets || !choosable;
  const choiceId = useId();
  const assets = additionalAssetDownloads(entries);
  const checkpoints = entries.filter((e) => e.checkpoint !== false);
  const modelSize = checkpoints.some((e) => e.bytes <= 0)
    ? "Size unknown"
    : formatDownloadBytes(downloadBytes(checkpoints));
  const fullSize = entries.some((e) => e.bytes <= 0)
    ? "Size unknown"
    : formatDownloadBytes(downloadBytes(entries));
  const displayName = modelLabel
    ?.replace(/^[^/]+\//, "")
    .replace(/-GGUF(?=\s|$)/i, "");
  const assetSize = assets.some((e) => e.bytes <= 0)
    ? "Size unknown"
    : formatDownloadBytes(downloadBytes(assets));
  const total = includeAssets ? fullSize : modelSize;
  const shared = sharedFilesNote(includeAssets ? entries : checkpoints);
  return (
    <>
      <AlertDialogHeader className="flex flex-row flex-wrap items-center justify-between gap-x-4 gap-y-2 text-left sm:group-data-[size=default]/alert-dialog-content:place-items-center">
        <AlertDialogTitle className="shrink-0">Download model files?</AlertDialogTitle>
        <AlertDialogDescription className="min-w-0 text-xs break-words sm:ml-auto sm:text-right">
          {displayName ?? "Choose which files to download."}
        </AlertDialogDescription>
      </AlertDialogHeader>
      <div
        className={cn("relative text-sm", (checking || optional) && "min-h-[calc(246px*var(--ui-space-scale,1))]")}
        aria-busy={checking}
      >
        {checking && (
          <div
            role="status"
            className="absolute inset-0 flex items-center justify-center gap-3 text-muted-foreground"
          >
            <Spinner />
            Checking required files…
          </div>
        )}
        <div
          className="space-y-4"
          style={{ visibility: checking ? "hidden" : "visible" }}
        >
          {offers && <DownloadOffers offers={offers.offers} state={builds} />}
          {optional && (checkpoints.length > 0 || checking) && (
            <div className="flex justify-between gap-4">
              <span>Model files</span>
              <span className="tabular-nums">
                {formatDownloadBytes(downloadBytes(checkpoints))}
              </span>
            </div>
          )}
          {optional && (
            <div className="space-y-4" style={assets.length > 0 && choosable ? undefined : { visibility: "hidden" }}>
              <div className="flex items-center gap-3">
                <CheckboxPrimitive.Root
                  id={choiceId}
                  checked={includeAssets}
                  onCheckedChange={(checked) => setIncludeAssets(checked === true)}
                  className="relative flex size-4 shrink-0 cursor-pointer items-center justify-center rounded-full border-0 bg-transparent p-0 leading-none outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
                >
                  <svg
                    aria-hidden="true"
                    viewBox="0 0 16 16"
                    width="16"
                    height="16"
                    className="block size-4 shrink-0 overflow-visible"
                  >
                    <circle
                      cx="8"
                      cy="8"
                      r="7.5"
                      className={
                        includeAssets
                          ? "fill-emerald-600 stroke-emerald-600"
                          : "fill-transparent stroke-input"
                      }
                    />
                    {includeAssets && <circle cx="8" cy="8" r="3" fill="white" />}
                  </svg>
                </CheckboxPrimitive.Root>
                <label htmlFor={choiceId} className="cursor-pointer">
                  Include required files
                </label>
                <span className="ml-auto shrink-0 tabular-nums">{assetSize}</span>
              </div>
              <ul className="mt-3 h-12 space-y-2 overflow-y-auto pl-7 text-xs text-muted-foreground">
                {assets.map((entry, i) => (
                  <li
                    key={`${entry.repoId}:${i}`}
                    className="flex justify-between gap-4"
                  >
                    <span title={entry.repoId}>{assetLabel(entry)}</span>
                    <span className="shrink-0 tabular-nums">
                      {formatDownloadBytes(entry.bytes)}
                    </span>
                  </li>
                ))}
              </ul>
              <p className="text-xs leading-relaxed text-muted-foreground">
                Required to run · Shared across compatible variants
              </p>
            </div>
          )}
          {optional && (
            <div className="flex justify-between border-t pt-4 font-medium">
              <span>Total download</span>
              <span className="tabular-nums">{total}</span>
            </div>
          )}
          {shared && <p className="text-xs text-muted-foreground">{shared}</p>}
          <p className="text-xs text-muted-foreground">
            Downloading will not load this model or switch your current model.
          </p>
        </div>
      </div>
      <AlertDialogFooter>
        <AlertDialogCancel>Cancel</AlertDialogCancel>
        <AlertDialogAction
          variant="dark"
          disabled={checking || entries.length === 0}
          className="w-full sm:w-auto sm:min-w-32"
          onClick={(e) => {
            e.preventDefault();
            onConfirm(includeAssets || assets.length === 0, {
              entries,
              offer: builds.offer ?? undefined,
              engine: builds.engine,
            });
          }}
        >
          {offers && total !== "Size unknown" && entries.length > 0 ? `Download ${total}` : "Download"}
        </AlertDialogAction>
      </AlertDialogFooter>
    </>
  );
}
