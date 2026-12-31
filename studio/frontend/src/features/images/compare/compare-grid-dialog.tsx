// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { downloadBlobStreaming, isDownloadCancelled } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { type GridResult, useCompareStore } from "./compare-store";

export function CompareGridDialog() {
  const grids = useCompareStore((s) => s.grids);
  const open = useCompareStore((s) => s.open);
  const download = (g: GridResult, i: number) => {
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    void downloadBlobStreaming(g.blob, `compare-grid-${stamp}${grids.length > 1 ? `-${i + 1}` : ""}.png`).catch((err) => {
      // Cancelling the save dialog is not a failure; a native open / write / finalize error is.
      if (!isDownloadCancelled(err)) {
        toast.error(err instanceof Error ? `Could not save the grid: ${err.message}` : "Could not save the grid");
      }
    });
  };
  return (
    <Dialog open={open && grids.length > 0} onOpenChange={(next) => useCompareStore.setState({ open: next })}>
      <DialogContent className="corner-squircle dialog-soft-surface gap-4 sm:max-w-5xl">
        <DialogHeader>
          <DialogTitle>Compare grid</DialogTitle>
          <DialogDescription>
            Each cell is also in the gallery with its own recipe. The PNG carries the grid's parameters.
          </DialogDescription>
        </DialogHeader>
        <div className="max-h-[70dvh] space-y-4 overflow-auto">
          {grids.map((g, i) => (
            <figure key={g.url} className="space-y-2">
              <img src={g.url} alt={g.title || "Compare grid"} className="mx-auto max-w-full rounded-lg" />
              <figcaption className="flex items-center justify-between gap-2 text-xs text-muted-foreground">
                <span>
                  {g.title ? `${g.title}, ` : ""}
                  {g.width} x {g.height}
                </span>
                <Button type="button" size="sm" variant="secondary" onClick={() => download(g, i)}>
                  Download PNG
                </Button>
              </figcaption>
            </figure>
          ))}
        </div>
      </DialogContent>
    </Dialog>
  );
}
