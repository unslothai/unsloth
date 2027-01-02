// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import {
  MODEL_DISPLAY_NAME_MAX,
  modelDisplayNameOf,
  normalizeModelDisplayName,
  useModelDisplayNamesStore,
} from "@/features/model-picker";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";

/** Renames a model in the picker and the composer. An empty name brings back the original. */
export function ModelNameDialog({
  modelId,
  originalName,
  onClose,
}: {
  modelId: string;
  originalName: string;
  onClose: () => void;
}) {
  const t = useT();
  const setName = useModelDisplayNamesStore((s) => s.setName);
  const [current] = useState(
    () => modelDisplayNameOf(useModelDisplayNamesStore.getState().names, modelId) ?? "",
  );
  const [draft, setDraft] = useState(current || originalName);
  const save = (name: string) => {
    const clean = normalizeModelDisplayName(name);
    // Normalized too: a long original saved unchanged would come back as its shortened self.
    void setName(
      modelId,
      clean === normalizeModelDisplayName(originalName) ? "" : clean,
    ).then((saved) => {
      if (!saved) toast.error(t("composerModelPicker.rename.failed"));
    });
    onClose();
  };
  return (
    <Dialog open={true} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="corner-squircle dialog-soft-surface gap-5 sm:max-w-md">
        <DialogHeader>
          <DialogTitle className="text-ui-21">{t("composerModelPicker.rename.title")}</DialogTitle>
          <DialogDescription>{t("composerModelPicker.rename.description")}</DialogDescription>
        </DialogHeader>
        <div className="flex min-w-0 flex-col gap-2">
          <input
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.nativeEvent.isComposing) {
                event.preventDefault();
                save(draft);
              }
            }}
            onFocus={(event) => event.currentTarget.select()}
            autoFocus
            maxLength={MODEL_DISPLAY_NAME_MAX}
            placeholder={originalName}
            aria-label={t("composerModelPicker.rename.field")}
            className="w-full rounded-full border border-border bg-background px-4 py-3 text-base outline-none transition-colors placeholder:text-muted-foreground focus:border-ring dark:border-transparent dark:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:focus:border-ring"
          />
          <span className="break-all px-4 font-mono text-xs text-muted-foreground">{modelId}</span>
        </div>
        <DialogFooter className="flex-wrap gap-2 sm:justify-end">
          {current ? (
            <Button type="button" variant="ghost" className="sm:mr-auto" onClick={() => save("")}>
              {t("composerModelPicker.rename.reset")}
            </Button>
          ) : null}
          <Button type="button" variant="ghost" onClick={onClose}>
            {t("common.cancel")}
          </Button>
          <Button type="button" variant="dark" onClick={() => save(draft)}>
            {t("common.save")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
