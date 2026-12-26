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
import { useT } from "@/i18n";

export function LlamaCppImportDialog({
  open,
  onOpenChange,
  onChooseFile,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  onChooseFile: () => void;
}) {
  const t = useT();
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="gap-5 p-7 sm:max-w-[calc(480px*var(--ui-space-scale,1))]">
        <DialogHeader>
          <DialogTitle>{t("settings.importExport.llamaCppTitle")}</DialogTitle>
          <DialogDescription>
            {t("settings.importExport.llamaCppIntro")}
          </DialogDescription>
        </DialogHeader>
        <ol className="flex list-decimal flex-col gap-2 pl-5 text-sm marker:text-muted-foreground">
          <li>{t("settings.importExport.llamaCppOpen")}</li>
          <li>{t("settings.importExport.llamaCppExport")}</li>
          <li>{t("settings.importExport.llamaCppChoose")}</li>
        </ol>
        <DialogFooter>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => onOpenChange(false)}
          >
            {t("common.cancel")}
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => {
              onOpenChange(false);
              onChooseFile();
            }}
          >
            {t("settings.importExport.chooseFile")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
