// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Spinner } from "@/components/ui/spinner";
import { createElement } from "react";
import { toast as sonner } from "sonner";
import { saysPyTorchIsMissing, upgradeAction } from "./full-install-prompt";

function createLoadingToastIcon() {
  return createElement(Spinner, {
    className: "size-4 text-muted-foreground",
  });
}

// Sonner opens a toast by timer but closes it two animation frames later. If both frames come before
// the timer, the toast stays for good, so close it again. Only then: a second close repeats onDismiss.
const closeToast = sonner.dismiss;
sonner.dismiss = (id) => {
  const closed = closeToast(id);
  if (id != null) {
    let framesPassed = false;
    requestAnimationFrame(() => requestAnimationFrame(() => {
      framesPassed = true;
    }));
    setTimeout(() => {
      if (framesPassed && !sonner.getToasts().some((toast) => toast.id === id)) closeToast(id);
    });
  }
  return closed;
};

const error: typeof sonner.error = (message, options) =>
  sonner.error(
    message,
    !options?.action && [message, options?.description].some(saysPyTorchIsMissing)
      ? { ...options, action: upgradeAction(undefined, false) }
      : options,
  );

export const toast: typeof sonner = Object.assign(
  ((message, options) => sonner(message, options)) as typeof sonner,
  sonner,
  { error },
);
export type { ExternalToast } from "sonner";
export { createLoadingToastIcon };
