// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { COMPOSER_INPUT_SELECTOR } from "@/features/settings/hooks/use-shortcut";
import { useT } from "@/i18n";
import { type ReactNode, useState } from "react";

export function DialogForm({
  title,
  description,
  submitLabel,
  busy,
  wide,
  footerStart,
  onSubmit,
  onCancel,
  onClose,
  children,
}: {
  title: string;
  description: string;
  submitLabel: string;
  busy: boolean;
  wide?: boolean;
  footerStart?: ReactNode;
  onSubmit: () => void;
  /** Where Cancel leads when it is not out of the dialog. */
  onCancel?: () => void;
  onClose: () => void;
  children: ReactNode;
}) {
  const t = useT();
  const [opener] = useState(() => document.activeElement);
  return (
    <Dialog open={true} onOpenChange={(open) => !open && !busy && onClose()}>
      <DialogContent
        className={wide ? "sm:max-w-lg" : "sm:max-w-sm"}
        onOpenAutoFocus={(event) => {
          const input = (
            event.currentTarget as HTMLElement
          ).querySelector<HTMLElement>("[data-slot=input]");
          if (!input) return;
          event.preventDefault();
          input.focus();
        }}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          // The banner's button is gone once it has done its job.
          const next = opener?.isConnected
            ? opener
            : document.querySelector(COMPOSER_INPUT_SELECTOR);
          (next as HTMLElement | null)?.focus();
        }}
      >
        <form
          onSubmit={(event) => {
            event.preventDefault();
            // Not the dialogs this one is opened from.
            event.stopPropagation();
            onSubmit();
          }}
        >
          <DialogHeader>
            <DialogTitle>{title}</DialogTitle>
            <DialogDescription>{description}</DialogDescription>
          </DialogHeader>
          {children}
          <DialogFooter className="mt-5">
            {footerStart}
            <Button
              type="button"
              variant="outline"
              disabled={busy}
              onClick={onCancel ?? onClose}
            >
              {t("common.cancel")}
            </Button>
            <Button type="submit" variant="dark" disabled={busy}>
              {submitLabel}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}
