// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { isExternalModelId } from "@/features/chat/external-providers";
import { useT } from "@/i18n";
import { errorMessage } from "@/lib/error-message";
import { toast } from "@/lib/toast";
import { MagicWand01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";
import { type AssistantDraft, draftAssistant } from "../../draft-assistant";
import { useLoadedModel } from "../../hooks/use-loaded-model";
import { EditorCard } from "./editor-section";

/** A new assistant's first draft from a one-line idea, written by the loaded model into the fields below. */
export function AssistantDrafter({ onDraft }: { onDraft: (draft: AssistantDraft) => void }) {
  const t = useT();
  const checkpoint = useLoadedModel();
  const [idea, setIdea] = useState("");
  const [drafting, setDrafting] = useState(false);
  const abort = useRef<AbortController | null>(null);
  useEffect(() => () => abort.current?.abort(), []);
  const canDraft = Boolean(checkpoint) && !isExternalModelId(checkpoint);

  async function run() {
    if (abort.current) {
      abort.current.abort();
      return;
    }
    const controller = new AbortController();
    abort.current = controller;
    setDrafting(true);
    try {
      onDraft(await draftAssistant(idea.trim(), checkpoint!, controller.signal));
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError")) {
        toast.error(t("characters.assistants.draftFailed"), { description: errorMessage(error) });
      }
    } finally {
      if (abort.current === controller) abort.current = null;
      setDrafting(false);
    }
  }

  return (
    <EditorCard>
      <div className="flex flex-col gap-1">
        <span className="text-ui-14 font-semibold text-foreground">{t("characters.assistants.draftTitle")}</span>
        <span className="text-ui-13 text-muted-foreground">
          {canDraft ? t("characters.assistants.draftHint") : t("characters.assistants.draftNeedsModel")}
        </span>
      </div>
      <div className="flex flex-col gap-2 sm:flex-row sm:items-start">
        <Textarea
          value={idea}
          rows={2}
          maxLength={2000}
          disabled={!canDraft}
          placeholder={t("characters.assistants.draftPlaceholder")}
          aria-label={t("characters.assistants.draftTitle")}
          className="min-h-14 flex-1 font-sans"
          onChange={(event) => setIdea(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && (event.metaKey || event.ctrlKey) && idea.trim() && !drafting) void run();
          }}
        />
        <Button variant="outline" disabled={!canDraft || (!idea.trim() && !drafting)} onClick={() => void run()} data-testid="draft-assistant">
          <HugeiconsIcon icon={MagicWand01Icon} strokeWidth={1.75} className={drafting ? "size-icon animate-pulse" : "size-icon"} />
          {drafting ? t("characters.assistants.drafting") : t("characters.assistants.draft")}
        </Button>
      </div>
    </EditorCard>
  );
}
