// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useEffect, useState } from "react";
import { cn } from "@/lib/utils";
import { selectActiveJob, useDownloadManagerStore } from "../download-manager";
import { useOnlineStatus } from "../hooks/use-online-status";
import { type GgufVariantsResponse, listGgufVariants } from "../inventory/api";
import { useGgufVariantsCacheVersion } from "../inventory/use-gguf-variants-cache-version";
import type { HubModelRunSelection } from "../lib/model-run-selection";
import { formatBytes } from "../lib/format";
import { fingerprintToken } from "../lib/token-fingerprint";
import { useHfTokenStore } from "../stores/hf-token-store";
import { DotTag } from "./dot-tag";
import { ModelRunActionButton, useConfigureIntent } from "./download-card";
import { MlxUpdateAction } from "./mlx-update-action";

export function MlxPrecisionCard({
  repoId,
  onRun,
  onConfigure,
  configureIntent,
  runPending = false,
  cachePath,
  activeQuant = null,
  isLoadingThisModel = false,
}: {
  repoId: string;
  onRun?: (selection: HubModelRunSelection) => void;
  onConfigure?: (selection: HubModelRunSelection) => void;
  /** A row's "Edit default config", for a repo whose only runnable copies are these folders. */
  configureIntent?: number;
  runPending?: boolean;
  /** The cached copy an update writes into. */
  cachePath?: string | null;
  activeQuant?: string | null;
  isLoadingThisModel?: boolean;
}) {
  const hfToken = useHfTokenStore((s) => s.token);
  const online = useOnlineStatus();
  const version = useGgufVariantsCacheVersion(repoId);
  const jobActive = useDownloadManagerStore((s) =>
    Boolean(selectActiveJob(s, "model", repoId)),
  );
  // Scoped, so a refetch after a download keeps the card and its pick, and another repo starts afresh.
  const scope = `${repoId}::${fingerprintToken(hfToken)}`;
  const [fetched, setFetched] = useState<{
    scope: string;
    version: string;
    listing: GgufVariantsResponse | null;
  }>();
  const [picked, setPicked] = useState<{ scope: string; quant: string }>();

  useEffect(() => {
    const controller = new AbortController();
    listGgufVariants(repoId, hfToken || undefined, {
      signal: controller.signal,
    })
      .then((res) => {
        if (controller.signal.aborted) return;
        const mlx = res.variant_format === "mlx" && res.variants.length > 0;
        setFetched({ scope, version, listing: mlx ? res : null });
      })
      .catch(() => undefined);
    return () => controller.abort();
  }, [repoId, hfToken, version, scope]);

  const listing = fetched?.scope === scope ? fetched.listing : null;
  const pickedQuant =
    picked?.scope === scope ? picked.quant : listing?.default_variant;
  const picks = listing?.variants;
  const chosen = picks?.find((v) => v.quant === pickedQuant) ?? picks?.[0];
  const selection: HubModelRunSelection | null = chosen
    ? {
        ggufVariant: chosen.quant,
        ggufFilename: chosen.filename,
        expectedBytes: chosen.size_bytes,
        precisionFolder: true,
        downloaded: chosen.downloaded === true,
      }
    : null;
  useConfigureIntent(
    configureIntent,
    selection && onRun && onConfigure ? () => onConfigure(selection) : null,
  );
  if (!listing || !chosen || !selection) return null;
  // A listing read before the last download ended still calls the updated folder stale.
  const canUpdate =
    fetched?.version === version &&
    online &&
    chosen.downloaded === true &&
    chosen.update_available === true &&
    !jobActive &&
    !runPending &&
    !isLoadingThisModel &&
    activeQuant?.toLowerCase() !== chosen.quant.toLowerCase();

  return (
    <div className="hub-download-card" data-mlx-precision-card={true}>
      <div className="px-3 pt-2 text-ui-12 text-muted-foreground">
        Precision
      </div>
      <div
        role="radiogroup"
        aria-label="Precision"
        className="flex flex-col px-1.5 pb-1.5 pt-1"
      >
        {listing.variants.map((v) => (
          <button
            key={v.quant}
            type="button"
            role="radio"
            aria-checked={v.quant === chosen.quant}
            onClick={() => setPicked({ scope, quant: v.quant })}
            className={cn(
              "flex h-8 items-center gap-2 rounded-md px-1.5 text-left text-ui-12",
              v.quant === chosen.quant
                ? "bg-accent text-foreground"
                : "text-muted-foreground hover:bg-accent/60",
            )}
          >
            <span className="font-medium text-foreground">{v.quant}</span>
            {listing.default_variant === v.quant && (
              <span>same as the repo root</span>
            )}
            <span className="ml-auto flex items-center gap-2">
              {v.downloaded && <DotTag tone="success" label="On device" />}
              <span className="tabular-nums">{formatBytes(v.size_bytes)}</span>
            </span>
          </button>
        ))}
      </div>
      {(onRun || canUpdate) && (
        <div className="flex items-center justify-end">
          {canUpdate && (
            <MlxUpdateAction
              repoId={repoId}
              variant={chosen.quant}
              expectedBytes={chosen.download_size_bytes ?? chosen.size_bytes}
              cachePath={cachePath}
            />
          )}
          {onRun && (
            <ModelRunActionButton
              label={`Configure and run ${repoId} ${chosen.quant}`}
              loading={runPending}
              onClick={() => onRun(selection)}
              onConfigure={onConfigure ? () => onConfigure(selection) : undefined}
            />
          )}
        </div>
      )}
    </div>
  );
}
