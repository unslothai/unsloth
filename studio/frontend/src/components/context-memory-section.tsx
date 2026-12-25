// SPDX-License-Identifier: AGPL-3.0-only

import { DisclosureSummary } from "@/components/context-summary";
import type { ContextMemorySnapshot } from "@/features/settings/api/learned-memory";
import { useT } from "@/i18n";
import { useEffect, useState } from "react";

const scopeLabels = {
  personal: "context.memoryPersonal",
  project: "context.memoryProject",
} as const;

/** Reads only while expanded; `load` must be referentially stable. */
export function ContextMemorySection({
  title,
  load,
  onManage,
  refreshKey,
}: {
  title?: string;
  load: () => Promise<ContextMemorySnapshot>;
  onManage?: () => void;
  refreshKey?: string | number | boolean;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [snapshot, setSnapshot] = useState<ContextMemorySnapshot | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (!open) return;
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
  }, [load, open, refreshKey]);
  const unavailableReason =
    snapshot?.status === "settings_disabled"
      ? t("context.memorySettingsDisabled")
      : snapshot?.status === "project_disabled"
        ? t("context.memoryProjectDisabled")
        : snapshot?.status === "missing_thread"
          ? t("context.memoryUnsaved")
          : snapshot?.status === "thread_disabled"
            ? t("context.memoryThreadDisabled")
            : undefined;
  return (
    <details
      className="border-t border-border/60 pt-2.5"
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <DisclosureSummary className="text-ui-13 font-normal leading-5">
        {title ?? t("context.memoryFacts")}
      </DisclosureSummary>
      {open && (
        <div className="mt-2 grid gap-2 text-ui-13 leading-5">
          {error && (
            <p role="alert" className="text-xs text-destructive">
              {error}
            </p>
          )}
          {!snapshot && !error && (
            <p role="status" className="text-xs text-muted-foreground">
              {t("common.loading")}
            </p>
          )}
          {snapshot && (
            <>
              {unavailableReason && (
                <p className="text-xs text-muted-foreground">
                  {unavailableReason}
                </p>
              )}
              {snapshot.status === "enabled" && (
                <>
                  {(["personal", "project"] as const).map((scope) => {
                    const facts = snapshot.facts.filter(
                      (fact) => fact.scope === scope,
                    );
                    return (
                      facts.length > 0 && (
                        <div key={scope}>
                          <h3 className="text-xs font-medium">
                            {t(scopeLabels[scope])}
                          </h3>
                          <ul className="mt-1 list-disc space-y-1 ps-4">
                            {facts.map(({ key, value }) => (
                              <li
                                key={key}
                                className="whitespace-pre-wrap break-words"
                              >
                                {value}
                              </li>
                            ))}
                          </ul>
                        </div>
                      )
                    );
                  })}
                  <details className="border-t border-border/50 pt-2">
                    <DisclosureSummary className="text-xs font-medium">
                      {t("context.memorySavedHere", {
                        count: snapshot.saved_here.length,
                      })}
                    </DisclosureSummary>
                    {snapshot.saved_here.length ? (
                      <ul className="mt-2 space-y-2">
                        {snapshot.saved_here.map((fact) => (
                          <li
                            key={fact.scope + "." + fact.key}
                            className="break-words"
                          >
                            <span className="me-2 text-xs text-muted-foreground">
                              {t(scopeLabels[fact.scope])}
                            </span>
                            {fact.value}
                          </li>
                        ))}
                      </ul>
                    ) : (
                      <p className="mt-2 text-xs text-muted-foreground">
                        {t("context.memoryNoneSavedHere")}
                      </p>
                    )}
                  </details>
                  {!snapshot.facts.length && !snapshot.omitted && (
                    <p className="text-xs text-muted-foreground">
                      {t("context.memoryNone")}
                    </p>
                  )}
                  {!!snapshot.omitted && (
                    <p className="text-xs text-muted-foreground">
                      {t("context.memoryOmitted", { count: snapshot.omitted })}
                    </p>
                  )}
                </>
              )}
              {onManage && (
                <button
                  type="button"
                  className="w-fit text-xs text-muted-foreground underline underline-offset-4 hover:text-foreground"
                  onClick={onManage}
                >
                  {t("context.memoryManage")}
                </button>
              )}
            </>
          )}
        </div>
      )}
    </details>
  );
}
