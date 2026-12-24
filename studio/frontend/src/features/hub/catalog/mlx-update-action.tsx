// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Refresh01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useState } from "react";
import { downloadManager } from "../download-manager";
import { useOnlineStatus } from "../hooks/use-online-status";
import { checkCheckpointUpdate } from "../inventory/api";
import { useGgufVariantsCacheVersion } from "../inventory/use-gguf-variants-cache-version";
import { fingerprintToken } from "../lib/token-fingerprint";
import { useHfTokenStore } from "../stores/hf-token-store";
import { UpdateConfirmDialog } from "./download-card";

/** Whether a downloaded MLX copy's root weights are behind the Hub; false while unknown. */
export function useMlxRootUpdate(
  repoId: string,
  loadId: string | null | undefined,
  enabled: boolean,
): boolean {
  const hfToken = useHfTokenStore((s) => s.token);
  const online = useOnlineStatus();
  // A finished download invalidates the repo's listing; the verdict is read again with it.
  const version = useGgufVariantsCacheVersion(repoId);
  const key = `${repoId}::${loadId ?? ""}::${fingerprintToken(hfToken)}::${version}`;
  const [answer, setAnswer] = useState<{ key: string; stale: boolean }>();
  const checking = enabled && online;
  useEffect(() => {
    if (!checking) return;
    let live = true;
    checkCheckpointUpdate(repoId, hfToken || undefined, loadId).then(
      (stale) => live && setAnswer({ key, stale }),
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [checking, key, repoId, hfToken, loadId]);
  return checking && answer?.key === key && answer.stale;
}

/** Re-downloads one MLX copy into the cache it lives in: the root weights, or one precision folder. */
export function MlxUpdateAction({
  repoId,
  variant,
  expectedBytes,
  cachePath,
}: {
  repoId: string;
  variant: string | null;
  expectedBytes: number;
  cachePath?: string | null;
}) {
  const [open, setOpen] = useState(false);
  const target = variant ? `${repoId} (${variant})` : repoId;
  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        aria-label={`Update ${target}`}
        className="hub-action-btn ml-1 text-amber-700 dark:text-amber-300"
      >
        <HugeiconsIcon icon={Refresh01Icon} strokeWidth={1.75} />
        Update
      </button>
      <UpdateConfirmDialog
        open={open}
        onOpenChange={setOpen}
        title={variant ? "Update precision?" : "Update model?"}
        updating={false}
        onConfirm={() => {
          setOpen(false);
          void downloadManager.requestStart({
            kind: "model",
            repoId,
            variant,
            expectedBytes,
            ...(cachePath
              ? { updateCachePath: cachePath }
              : { downloadDir: null }),
          });
        }}
        description={
          <>
            This will re-download the latest version of{" "}
            <span className="font-medium text-foreground">{target}</span> from
            Hugging Face.
          </>
        }
      />
    </>
  );
}
