// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
import { useT } from "@/i18n";
import { type ReactElement, useEffect } from "react";
import { useCommandPrompt } from "../api/command-approval";
import { formatCommand } from "../utils/command-approval-gate";

export function RecipeCommandDialog(): ReactElement {
  const t = useT();
  const prompt = useCommandPrompt();

  // Leaving the page declines, so the waiting run ends.
  useEffect(() => () => useCommandPrompt.getState()?.answer(false), []);

  return (
    <AlertDialog
      open={prompt !== null}
      onOpenChange={(open) => {
        if (!open) prompt?.answer(false);
      }}
    >
      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle dir="auto">{t("recipeCommand.title")}</AlertDialogTitle>
          <AlertDialogDescription dir="auto">
            {t("recipeCommand.body")}
          </AlertDialogDescription>
        </AlertDialogHeader>
        {/* No inner scroll box: Run stays below every command it starts. */}
        <div className="min-w-0 space-y-3">
          {prompt?.commands.map((item) => (
            <div key={item.approval} className="space-y-1">
              <p className="wrap-anywhere text-sm font-medium text-foreground">
                {item.name}
              </p>
              <code
                dir="ltr"
                className="block select-text whitespace-pre-wrap wrap-anywhere rounded-md bg-muted/50 p-2 font-mono text-ui-11"
              >
                {formatCommand(item)}
              </code>
              {item.env.length > 0 && (
                <p dir="auto" className="wrap-anywhere text-left text-xs text-muted-foreground">
                  {t("recipeCommand.env", { names: item.env.join(", ") })}
                </p>
              )}
            </div>
          ))}
        </div>
        <AlertDialogFooter>
          <AlertDialogCancel onClick={() => prompt?.answer(false)}>
            {t("common.cancel")}
          </AlertDialogCancel>
          <AlertDialogAction onClick={() => prompt?.answer(true)}>
            {t("recipeCommand.run")}
          </AlertDialogAction>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}
