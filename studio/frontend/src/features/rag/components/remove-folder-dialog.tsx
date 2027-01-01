// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { ConfirmDestructiveDialog } from "@/components/confirm-destructive-dialog";

export interface FolderToRemove {
  name: string;
  ids: string[];
}

export function RemoveFolderDialog({
  folder,
  onClose,
  onConfirm,
}: {
  folder: FolderToRemove | null;
  onClose: () => void;
  onConfirm: (ids: string[]) => void;
}) {
  const count = folder?.ids.length ?? 0;
  return (
    <ConfirmDestructiveDialog
      open={folder !== null}
      title="Remove folder"
      description={`Remove "${folder?.name}" and its ${count} file${count === 1 ? "" : "s"}? The uploaded copies and their index are deleted. Your original folder is not touched.`}
      confirmLabel="Remove"
      onOpenChange={(open) => !open && onClose()}
      onConfirm={() => {
        onClose();
        if (folder) onConfirm(folder.ids);
      }}
    />
  );
}
