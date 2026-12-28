// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useRef } from "react";

import { Dialog, DialogContent, DialogTitle } from "@/components/ui/dialog";
import type { LibraryItem } from "@/features/library/api";
import type { AudioGalleryClip } from "../api";
import type { RecordPage } from "../records/record-page";
import { recordTitle } from "../records/use-record";
import { cn } from "@/lib/utils";
import { type ClipActions, ClipDetails } from "./clip-details";
import { DIALOG } from "./look";
import "./simple.css";

export function ClipDialog({
  item,
  clip,
  page,
  actions,
  onClose,
  onOpenItem,
}: {
  item: LibraryItem;
  clip: AudioGalleryClip | null;
  page: RecordPage;
  actions: ClipActions;
  onClose: () => void;
  onOpenItem: (id: string) => void;
}) {
  const from = useRef(document.activeElement);
  return (
    <Dialog open={true} onOpenChange={(open) => !open && onClose()}>
      <DialogContent
        aria-describedby={undefined}
        showCloseButton={false}
        className={cn(
          DIALOG,
          "simple-page content-start p-5 max-sm:px-4 sm:max-w-[calc(46rem*var(--ui-space-scale,1))]",
        )}
        onOpenAutoFocus={(event) => event.preventDefault()}
        onEscapeKeyDown={(event) => {
          if (event.target instanceof HTMLInputElement) event.preventDefault();
        }}
        onCloseAutoFocus={(event) => {
          event.preventDefault();
          const tile = document.querySelector<HTMLElement>(
            `[data-wall-id="${CSS.escape(item.id)}"] [data-open]`,
          );
          (tile ?? (from.current as HTMLElement | null))?.focus({ preventScroll: true });
        }}
      >
        <DialogTitle className="sr-only">{recordTitle(item)}</DialogTitle>
        <ClipDetails
          item={item}
          clip={clip}
          page={page}
          actions={actions}
          onClose={onClose}
          onOpenItem={onOpenItem}
        />
      </DialogContent>
    </Dialog>
  );
}
