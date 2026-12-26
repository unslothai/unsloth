// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useDeferredValue } from "react";
import { useChatPreferencesStore } from "@/features/chat";
import { useT } from "@/i18n";
import { TypedMarkdown } from "./typed-markdown";

export function ComposerDraftPreview({ text }: { text: string }) {
  const plain = useChatPreferencesStore((s) => s.plainTextComposer);
  const draft = useDeferredValue(text);
  const t = useT();
  if (plain || !text.trim() || !draft.trim()) return null;
  return (
    <section
      aria-label={t("composerSettings.preview")}
      className="mb-3 min-w-0 rounded-lg border border-border/60 bg-muted/20 p-3 text-sm"
    >
      {/* Scroller inset by the padding: a flush scrollbar squares the rounded corners. */}
      <div className="max-h-48 min-w-0 overflow-auto">
      <div className="mb-2 text-xs text-muted-foreground">
        {t("composerSettings.preview")}
      </div>
      <TypedMarkdown text={draft} />
      </div>
    </section>
  );
}
