// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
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
import type { TransportConflictInfo } from "@/features/hub/download-manager";
import { useT } from "@/i18n";
import { richText } from "@/lib/rich-text";

export type { TransportConflictInfo } from "@/features/hub/download-manager";

export function TransportConflictDialog({
  conflict,
  onCancel,
  onKeepTransport,
  onSwitchTransport,
}: {
  conflict: TransportConflictInfo | null;
  onCancel: () => void;
  // Keep the partial's transport (may resume); switching transport always restarts.
  onKeepTransport: () => void;
  onSwitchTransport: () => void;
}) {
  const t = useT();
  const previousLabel = conflict?.previous.toUpperCase() ?? "";
  const nextLabel = conflict?.next.toUpperCase() ?? "";
  const description = richText(
    t(conflict?.resumable ? "composerModelPicker.transport.resumable" : "composerModelPicker.transport.restartOnly"),
    {
      previousMark: (
        <span className="font-medium text-foreground">{previousLabel}</span>
      ),
      nextMark: <span className="font-medium text-foreground">{nextLabel}</span>,
      previous: previousLabel,
      next: nextLabel,
    },
  );
  const primaryLabel = conflict?.resumable
    ? t("composerModelPicker.transport.resumeWith", { mode: previousLabel })
    : t("composerModelPicker.transport.restartWith", { mode: previousLabel });
  const secondaryLabel = t("composerModelPicker.transport.restartWith", { mode: nextLabel });
  return (
    <AlertDialog
      open={conflict !== null}
      onOpenChange={(o) => {
        if (!o) onCancel();
      }}
    >
      <AlertDialogContent className="sm:!max-w-[calc(22rem*var(--ui-space-scale,1))]">
        <AlertDialogHeader>
          <AlertDialogTitle>{t("composerModelPicker.transport.title")}</AlertDialogTitle>
          <AlertDialogDescription>{description}</AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter className="!flex !flex-col gap-2 sm:!flex-col sm:!justify-stretch">
          <AlertDialogAction
            className="w-full"
            onClick={(e) => {
              e.preventDefault();
              onKeepTransport();
            }}
          >
            {primaryLabel}
          </AlertDialogAction>
          <AlertDialogAction
            variant="outline"
            className="w-full !bg-transparent hover:!bg-transparent"
            onClick={(e) => {
              e.preventDefault();
              onSwitchTransport();
            }}
          >
            {secondaryLabel}
          </AlertDialogAction>
          <AlertDialogCancel className="w-full !bg-transparent hover:!bg-transparent">
            {t("common.cancel")}
          </AlertDialogCancel>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
