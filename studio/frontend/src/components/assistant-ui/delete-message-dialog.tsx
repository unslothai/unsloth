// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAuiState } from "@assistant-ui/react";
import { type FC, useState } from "react";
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
import { Checkbox } from "@/components/ui/checkbox";
import {
  useChatPreferencesStore,
  useDeleteMessageDialogStore,
} from "@/features/chat";
import { useT } from "@/i18n";

/** Mounted once per Thread: a message's own toolbar unmounts when the pointer leaves it. */
export const DeleteMessageDialog: FC = () => {
  const t = useT();
  const threadKey = useAuiState(({ threadListItem }) => threadListItem.id);
  const request = useDeleteMessageDialogStore((s) => s.request);
  const close = useDeleteMessageDialogStore((s) => s.close);
  const [dontAsk, setDontAsk] = useState(false);
  if (request === null || request.threadKey !== threadKey) return null;
  const confirm = () => {
    if (dontAsk) {
      useChatPreferencesStore.getState().setConfirmDeleteMessages(false);
    }
    request.confirm();
  };
  return (
    <AlertDialog open={true} onOpenChange={(next) => !next && close()}>
      <AlertDialogContent>
        <AlertDialogHeader className="place-items-start text-left">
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
        <AlertDialogFooter className="flex-row flex-wrap items-center justify-between gap-y-4">
          <label
            htmlFor="delete-message-dont-ask"
            className="flex cursor-pointer select-none items-center gap-2 text-ui-13 text-muted-foreground transition-colors hover:text-foreground"
          >
            <Checkbox
              id="delete-message-dont-ask"
              checked={dontAsk}
              onCheckedChange={(checked) => setDontAsk(checked === true)}
            />
            {t("messageActions.deleteConfirm.dontAsk")}
          </label>
          <div className="ml-auto flex gap-2">
            <AlertDialogCancel>{t("common.cancel")}</AlertDialogCancel>
            <AlertDialogAction variant="destructive" onClick={confirm}>
              {t("common.delete")}
            </AlertDialogAction>
          </div>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
};
