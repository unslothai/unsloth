// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { toast } from "@/lib/toast";

export type PickToastPhase = "preparing" | "queued" | "downloading" | "waiting" | "ready";

export interface PickToastOptions {
  describe: (phase: Exclude<PickToastPhase, "downloading">, modelName?: string) => unknown;
  classNames?: Record<string, string>;
}

export interface PickToast {
  show: (modelName?: string) => string;
  dismiss: (id: string | undefined) => void;
  dismissAll: () => void;
  setPhase: (id: string | undefined, phase: PickToastPhase, modelName?: string) => void;
  take: (id: string | undefined) => string | undefined;
}

// Images and Video share Sonner's store, so IDs must be unique across controllers.
let seq = 0;

export function createPickToast({ describe, classNames }: PickToastOptions): PickToast {
  let live: {
    id: string;
    /** A closed toast's id cannot be raised again while it fades. */
    toastId: string | null;
    modelName?: string;
  } | null = null;
  const nextId = () => {
    seq += 1;
    return `diffusion-pick:${seq}`;
  };

  const render = (phase: Exclude<PickToastPhase, "downloading">) => {
    if (!live) return;
    live.toastId ??= nextId();
    const id = live.toastId;
    toast(null, {
      id,
      description: describe(phase, live.modelName) as never,
      duration: Infinity,
      closeButton: true,
      ...(classNames ? { classNames } : {}),
      // Prevent updates from reopening a user-dismissed toast.
      onDismiss: () => {
        if (live?.toastId === id) live = null;
      },
    });
  };

  const dismissAll = () => {
    const gone = live?.toastId;
    live = null;
    if (gone) toast.dismiss(gone);
  };

  return {
    show: (modelName) => {
      dismissAll();
      const id = nextId();
      live = { id, toastId: id, modelName };
      render("preparing");
      return id;
    },
    dismiss: (id) => {
      if (id !== undefined && live?.id === id) dismissAll();
    },
    dismissAll,
    setPhase: (id, phase, modelName) => {
      if (id === undefined || live?.id !== id) return;
      live.modelName = modelName ?? live.modelName;
      if (phase !== "downloading") return render(phase);
      const gone = live.toastId;
      live.toastId = null;
      if (gone) toast.dismiss(gone);
    },
    take: (id) => {
      if (id === undefined || live?.id !== id) return undefined;
      const shown = live.toastId ?? undefined;
      live = null;
      return shown;
    },
  };
}
