// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAuiState } from "@assistant-ui/react";
import type { FC } from "react";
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
import { useDeleteMessageDialogStore } from "@/features/chat";
import { useT } from "@/i18n";

/** Mounted once per Thread: a message's own toolbar unmounts when the pointer leaves it. */
export const DeleteMessageDialog: FC = () => {
  const t = useT();
  const threadKey = useAuiState(({ threadListItem }) => threadListItem.id);
  const request = useDeleteMessageDialogStore((s) => s.request);
  const close = useDeleteMessageDialogStore((s) => s.close);
  if (request === null || request.threadKey !== threadKey) return null;
  return (
    <AlertDialog open={true} onOpenChange={(next) => !next && close()}>
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>
            {t("messageActions.deleteConfirm.title")}
          </AlertDialogTitle>
          <AlertDialogDescription>
            {t(
              request.role === "user"
                ? "messageActions.deleteConfirm.prompt"
                : "messageActions.deleteConfirm.reply",
            )}
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogFooter>
          <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
          <AlertDialogAction variant="destructive" onClick={request.confirm}>
            {t("common.delete")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
};
