// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { useIsAccountOwner } from "@/features/auth";
import {
  embeddingModelName,
  useEmbeddingModelStore,
  useSettingsDialogStore,
} from "@/features/settings";
import { cn } from "@/lib/utils";
import { useEffect, useState } from "react";
import { checkSearchLanguage } from "../api/rag-api";

/** Points out files in a language the search model was not made for, and the model that handles them. */
export function SearchLanguageNotice({
  kbId,
  projectId,
  indexed,
  className,
}: {
  kbId?: string;
  projectId?: string;
  /** How many files are ready; a new one is checked too. */
  indexed: number;
  className?: string;
}) {
  const isOwner = useIsAccountOwner();
  const openSettings = useSettingsDialogStore((s) => s.openDialog);
  const model = useEmbeddingModelStore((s) => s.settings?.embeddingModel);
  const [suggested, setSuggested] = useState<string | null>(null);

  // biome-ignore lint/correctness/useExhaustiveDependencies: a different search model changes the answer
  useEffect(() => {
    const scope = kbId ? { kbId } : projectId ? { projectId } : null;
    if (!scope || indexed === 0) {
      setSuggested(null);
      return;
    }
    let live = true;
    checkSearchLanguage(scope).then(
      (check) => {
        if (live)
          setSuggested(
            check.needsMultilingualModel ? check.suggestedModel : null,
          );
      },
      () => undefined,
    );
    return () => {
      live = false;
    };
  }, [kbId, projectId, indexed, model]);

  if (!suggested) return null;
  return (
    <div
      role="status"
      className={cn(
        "flex items-center justify-between gap-x-3 gap-y-2 rounded-xl bg-amber-500/10 px-3 py-2 text-sm max-sm:flex-col max-sm:items-start",
        className,
      )}
    >
      <p>
        Some files here are not in English, and the current search model often
        misses matches in other languages.{" "}
        {isOwner
          ? `Switch to ${embeddingModelName(suggested)} to search them properly.`
          : `Ask the owner to switch to ${embeddingModelName(suggested)} to search them properly.`}
      </p>
      {isOwner ? (
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="shrink-0"
          onClick={() =>
            openSettings("general", { scrollTarget: "general-rag-embedding" })
          }
        >
          Change model
        </Button>
      ) : null}
    </div>
  );
}
