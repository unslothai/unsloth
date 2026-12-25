// SPDX-License-Identifier: AGPL-3.0-only

import { DisclosureSummary } from "@/components/context-summary";
import type { ContextMemorySnapshot } from "@/features/settings/api/learned-memory";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ArrowRight02Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useState } from "react";

const SHOWN_FACTS = 4;
const OFF_REASONS = {
  settings_disabled: "context.memorySettingsDisabled",
  project_disabled: "context.memoryProjectDisabled",
  thread_disabled: "context.memoryThreadDisabled",
} as const;
const ROW = "px-3 py-2";

export function ContextMemorySection({
  title,
  load,
  onManage,
  refreshKey,
  control,
}: {
  title?: string;
  load: () => Promise<ContextMemorySnapshot>;
  onManage?: () => void;
  refreshKey?: string | number | boolean;
  /** Sits beside the summary: a control inside one would also open it. */
  control?: ReactNode;
}) {
  const t = useT();
  const [snapshot, setSnapshot] = useState<ContextMemorySnapshot | null>(null);
  const [showAll, setShowAll] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    let live = true;
    setError("");
    void load().then(
      (memory) => {
        if (live) setSnapshot(memory);
      },
      (cause: unknown) => {
        if (live) {
          setError(cause instanceof Error ? cause.message : String(cause));
        }
      },
    );
    return () => {
      live = false;
    };
  }, [load, refreshKey]);
  const status = snapshot?.status;
  const offReason =
    status && status in OFF_REASONS
      ? OFF_REASONS[status as keyof typeof OFF_REASONS]
      : undefined;
  const savedHere = new Set(
    snapshot?.saved_here.map(({ scope, key }) => `${scope}.${key}`),
  );
  const facts = (status === "enabled" ? (snapshot?.facts ?? []) : [])
    .map((fact) => ({ ...fact, id: `${fact.scope}.${fact.key}` }))
    .sort((a, b) => Number(savedHere.has(b.id)) - Number(savedHere.has(a.id)));
  const shown =
    showAll || facts.length <= SHOWN_FACTS + 1
      ? facts
      : facts.slice(0, SHOWN_FACTS);
  const note = offReason
    ? t(offReason)
    : status === "missing_thread"
      ? t("context.memoryUnsaved")
      : status === "enabled" && !facts.length && !snapshot?.omitted
        ? t("context.memoryNone")
        : undefined;
  return (
    <div className="relative border-t border-border/60 pt-2.5">
      {control && (
        <div className="absolute end-0 top-2.5 flex h-lh -translate-y-[0.5px] items-center text-ui-13 leading-5">
          {control}
        </div>
      )}
      <details>
        <DisclosureSummary
          className={cn("text-ui-13 font-normal leading-5", control && "me-10")}
          value={status === "enabled" ? facts.length : undefined}
        >
          {title ?? t("context.memoryFacts")}
        </DisclosureSummary>
        <div className="mt-2 divide-y divide-border/60 overflow-hidden rounded-lg bg-muted/50 text-ui-13 leading-5">
          {error && (
            <p role="alert" className={`${ROW} text-xs text-destructive`}>
              {error}
            </p>
          )}
          {!snapshot && !error && (
            <p role="status" className={`${ROW} text-xs text-muted-foreground`}>
              {t("common.loading")}
            </p>
          )}
          {note && (
            <p className={`${ROW} text-xs text-muted-foreground`}>{note}</p>
          )}
          {shown.length > 0 && (
            <ul className="divide-y divide-border/60">
              {shown.map((fact) => {
                const tags = [
                  ...(fact.scope === "project"
                    ? [t("context.memoryProject")]
                    : []),
                  ...(savedHere.has(fact.id)
                    ? [t("context.memorySavedHere")]
                    : []),
                ];
                return (
                  <li key={fact.id} className={ROW}>
                    <p
                      dir="auto"
                      title={fact.value}
                      className="line-clamp-3 whitespace-pre-wrap break-words"
                    >
                      {fact.value}
                    </p>
                    {tags.length > 0 && (
                      <p className="text-ui-11 leading-4 text-muted-foreground">
                        {tags.join(" · ")}
                      </p>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
          {shown.length < facts.length && (
            <button
              type="button"
              className={`${ROW} w-full text-start text-xs text-muted-foreground transition-colors hover:text-foreground focus-visible:text-foreground focus-visible:outline-none`}
              onClick={() => setShowAll(true)}
            >
              {t("context.memoryShowAll", { count: facts.length })}
            </button>
          )}
          {!!snapshot?.omitted && (
            <p className={`${ROW} text-xs text-muted-foreground`}>
              {t("context.memoryOmitted", { count: snapshot.omitted })}
            </p>
          )}
          {onManage && (
            <button
              type="button"
              className={`${ROW} flex w-full items-center justify-between gap-2 text-start text-xs text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:bg-muted focus-visible:text-foreground focus-visible:outline-none`}
              onClick={onManage}
            >
              {t("context.memoryManage")}
              <HugeiconsIcon
                icon={ArrowRight02Icon}
                strokeWidth={1.75}
                className="size-3.5 shrink-0 rtl:-scale-x-100"
              />
            </button>
          )}
        </div>
      </details>
    </div>
  );
}
