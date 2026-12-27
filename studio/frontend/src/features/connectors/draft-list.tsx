// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { FlowActions, FlowHead } from "@/components/flow-dialog";
import { Button } from "@/components/ui/button";
import { Spinner } from "@/components/ui/spinner";
import type { McpPasteServer } from "@/features/chat/api/mcp-servers-api";
import { useT } from "@/i18n";
import { DIVIDED_ROWS } from "@/lib/divided-rows";
import { cn } from "@/lib/utils";
import { CheckmarkCircle02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useRef, useState } from "react";
import { type Added, connectDraft } from "./connect-draft";
import { AppIcon, serverLogoId } from "./connector-layout";

/** A config with several servers: connect them all, or open one that needs more than a click. */
export function DraftList({ drafts, errors, done, onOpen, onAdded, onBack, onClose }: {
  drafts: readonly McpPasteServer[];
  errors: readonly string[];
  done: ReadonlySet<number>;
  onOpen: (index: number) => void;
  onAdded: (index: number, added: Added) => void;
  onBack: () => void;
  onClose: () => void;
}) {
  const t = useT();
  const [working, setWorking] = useState<number | null>(null);
  const [notes, setNotes] = useState<ReadonlyMap<number, string>>(new Map());
  const live = useRef(true);
  useEffect(() => {
    live.current = true;
    return () => { live.current = false; };
  }, []);

  const needs = (draft: McpPasteServer): string | null =>
    draft.cannot_start ? draft.cannot_start
      : draft.missing.length || draft.needs_secret ? t("settings.connectors.needsKey")
        : draft.blanks?.length ? t("settings.connectors.needsDetails")
        : draft.use_oauth ? t("settings.connectors.signInNeeded")
          : draft.exists ? t("chatExtras.projectFiles.added") : null;
  const simple = drafts.flatMap((draft, index) => (done.has(index) || needs(draft) || notes.has(index) ? [] : [index]));

  async function connectAll() {
    for (const index of simple) {
      setWorking(index);
      const outcome = await connectDraft(drafts[index], { wanted: () => live.current });
      if (!live.current || !outcome) return;
      if (outcome.kind === "added") onAdded(index, outcome);
      else {
        const note = outcome.kind === "failed" ? (outcome.reason ?? t("settings.connectors.failed"))
          : t(outcome.kind === "token" ? "settings.connectors.needsKey" : "settings.connectors.signInNeeded");
        setNotes((current) => new Map(current).set(index, note));
      }
    }
    setWorking(null);
  }

  return (
    <>
      <FlowHead
        title={t("settings.connectors.listTitle", { count: drafts.length })}
        description={t("settings.connectors.listHint")}
        onBack={working === null ? onBack : undefined}
      />
      <ul className={DIVIDED_ROWS} data-draft-list="">
        {drafts.map((draft, index) => {
          const note = done.has(index) ? null : (notes.get(index) ?? needs(draft));
          return (
            <li key={index} className="flex min-w-0 items-center gap-4 py-3.5" data-draft-row={draft.name}>
              <AppIcon connectorId={serverLogoId(draft.url)} name={draft.name} />
              <div className="flex min-w-0 flex-1 flex-col gap-0.5">
                <span className="truncate text-ui-15 font-medium">{draft.name}</span>
                <span dir="ltr" className="text-start text-xs text-muted-foreground [overflow-wrap:anywhere]">{draft.url}</span>
                {note && (
                  <span className={cn("text-xs text-pretty [overflow-wrap:anywhere]", draft.exists ? "text-muted-foreground" : "text-amber-700 dark:text-amber-500")}>{note}</span>
                )}
              </div>
              {done.has(index) ? (
                <span className="flex shrink-0 items-center gap-1.5 text-sm text-muted-foreground" role="status">
                  <HugeiconsIcon icon={CheckmarkCircle02Icon} className="size-4.5 text-primary motion-safe:animate-in motion-safe:zoom-in-50" />
                  {t("settings.connectors.connected")}
                </span>
              ) : working === index ? <Spinner className="size-4" /> : (
                <Button type="button" size="sm" variant="outline" disabled={working !== null} onClick={() => onOpen(index)}>
                  {t("settings.connectors.review")}
                </Button>
              )}
            </li>
          );
        })}
      </ul>
      {errors.length > 0 && <p className="pt-2 text-xs whitespace-pre-line text-muted-foreground">{errors.join("\n")}</p>}
      <FlowActions>
        {simple.length > 0 ? (
          <Button type="button" variant="primary" disabled={working !== null} onClick={() => void connectAll()} data-connect-all="">
            {t("settings.connectors.connectAll", { count: simple.length })}
          </Button>
        ) : (
          <Button type="button" variant="dark" disabled={working !== null} onClick={onClose}>{t("common.done")}</Button>
        )}
      </FlowActions>
    </>
  );
}
