// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { type ExternalToast, toast } from "@/lib/toast";

type ToastId = string | number;

export interface MediaLoadToast<P> {
  open: (progress: P, id?: ToastId) => void;
  update: (progress: P) => void;
  dismiss: () => void;
  setCancel: (onCancel: () => void) => void;
}

export function createMediaLoadToast<P>({
  toastOptions,
  onClosedChange,
}: {
  toastOptions: (progress: P, cancel: () => void) => ExternalToast;
  onClosedChange: (progress: P | null) => void;
}): MediaLoadToast<P> {
  let id: ToastId | null = null;
  let latest: P | null = null;
  let closed = false;
  let onCancel: (() => void) | null = null;
  const cancel = () => onCancel?.();

  // Raising a closed toast's id re-shows it, so a user close must stop raises.
  const onDismiss = (dismissed: { id: ToastId }) => {
    if (dismissed.id !== id) {
      return;
    }
    id = null;
    closed = true;
    onClosedChange(latest);
  };

  const raise = (progress: P, reuse?: ToastId): ToastId =>
    toast(null, { ...toastOptions(progress, cancel), ...(reuse != null ? { id: reuse } : {}), onDismiss });

  const dismiss = () => {
    if (id != null) {
      toast.dismiss(id);
    }
    id = null;
    latest = null;
    if (closed) {
      closed = false;
      onClosedChange(null);
    }
  };

  return {
    open: (progress, reuse) => {
      dismiss();
      latest = progress;
      id = raise(progress, reuse);
    },
    update: (progress) => {
      latest = progress;
      if (id != null) {
        raise(progress, id);
      } else if (closed) {
        onClosedChange(progress);
      }
    },
    dismiss,
    setCancel: (handler) => {
      onCancel = handler;
    },
  };
}
