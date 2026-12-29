// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";

export const UNDO_DELETE_MS = 8_000;

export interface DeferredDelete {
  undo: () => Promise<void>;
  /** `leaving`: the page is closing, so only a keepalive request goes out. */
  commit: (leaving: boolean) => Promise<void>;
}

const waiting = new Set<() => void>();
if (typeof window !== "undefined") {
  window.addEventListener("pagehide", () => {
    for (const leave of [...waiting]) leave();
  });
}

export function offerUndoDelete(message: string, { undo, commit }: DeferredDelete): void {
  let done = false;
  const settle = () => {
    if (done) return false;
    done = true;
    clearTimeout(timer);
    waiting.delete(leave);
    toast.dismiss(toastId);
    return true;
  };
  const leave = () => {
    if (settle()) void commit(true).catch(() => undefined);
  };
  const timer = setTimeout(() => {
    if (!settle()) return;
    commit(false).catch((error) => {
      toast.error("Could not delete", { description: error instanceof Error ? error.message : undefined });
      void undo().catch(() => undefined);
    });
  }, UNDO_DELETE_MS);
  waiting.add(leave);
  const toastId = toast(message, {
    duration: Number.POSITIVE_INFINITY,
    action: {
      label: "Undo",
      onClick: () => {
        if (!settle()) return;
        undo().catch((error) =>
          toast.error("Could not bring it back. It is in the archive in Settings.", {
            description: error instanceof Error ? error.message : undefined,
          }),
        );
      },
    },
  });
}
