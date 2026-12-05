// SPDX-License-Identifier: AGPL-3.0-only

import { Switch } from "@/components/ui/switch";
import { useEffect, useState } from "react";

export type ContextMemorySnapshot = {
  enabled: boolean;
  unavailableReason?: string;
  groups: readonly {
    label: string;
    facts: readonly { key: string; text: string }[];
  }[];
  savedHere?: readonly { key: string; text: string; scope: string }[];
  omitted?: number;
  rawText?: string;
};

/** Reads only while expanded. Supply a stable loader for the current conversation and
 * budget. Omit onEnabledChange to present read-only memory. */
export function ContextMemorySection({
  title = "Memory",
  load,
  onEnabledChange,
  disabled = false,
  refreshKey,
}: {
  title?: string;
  load: () => Promise<ContextMemorySnapshot>;
  onEnabledChange?: (enabled: boolean) => Promise<void>;
  disabled?: boolean;
  refreshKey?: string | number | boolean;
}) {
  const [open, setOpen] = useState(false);
  const [snapshot, setSnapshot] = useState<ContextMemorySnapshot | null>(null);
  const [saving, setSaving] = useState(false);
  const [revision, setRevision] = useState(0);
  const [error, setError] = useState("");
  useEffect(() => {
    if (!open) return;
    let live = true;
    setSnapshot(null);
    setError("");
    void load().then(
      (memory) => {
        if (live) setSnapshot(memory);
      },
      (cause: unknown) => {
        if (live)
          setError(cause instanceof Error ? cause.message : String(cause));
      },
    );
    return () => {
      live = false;
    };
  }, [load, open, revision, refreshKey]);
  async function toggle(enabled: boolean) {
    if (!onEnabledChange || saving) return;
    setSaving(true);
    setError("");
    try {
      await onEnabledChange(enabled);
      setRevision((old) => old + 1);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setSaving(false);
    }
  }
  return (
    <details
      className="border-t border-border/60 pt-2.5"
      onToggle={(event) => setOpen(event.currentTarget.open)}
    >
      <summary className="context-row-label cursor-pointer rounded-sm text-ui-13 font-normal leading-5 focus-visible:outline-ring">{title}</summary>
      {open && (
        <div className="mt-2 grid gap-2 text-ui-13 leading-5">
          {error && (
            <p role="alert" className="text-xs text-destructive">
              {error}
            </p>
          )}
          {!snapshot && !error && (
            <p role="status" className="text-xs text-muted-foreground">
              Loading memories…
            </p>
          )}
          {snapshot && (
            <>
              {onEnabledChange && (
                <label className="flex items-center justify-between gap-3">
                  Use memory
                  <Switch
                    aria-label="Use memory"
                    checked={snapshot.enabled}
                    disabled={
                      disabled || saving || !!snapshot.unavailableReason
                    }
                    onCheckedChange={(value) => void toggle(value)}
                  />
                </label>
              )}
              {!onEnabledChange &&
                !snapshot.enabled &&
                !snapshot.unavailableReason && (
                  <p className="text-xs text-muted-foreground">
                    Memory is off.
                  </p>
                )}
              {snapshot.unavailableReason && (
                <p className="text-xs text-muted-foreground">
                  {snapshot.unavailableReason}
                </p>
              )}
              {snapshot.enabled && (
                <>
                  {snapshot.groups.map(({ label, facts }) => (
                    <div key={label}>
                      <h3 className="text-xs font-medium">{label}</h3>
                      <ul className="mt-1 list-disc space-y-1 ps-4">
                        {facts.map(({ key, text }) => (
                          <li
                            key={key}
                            className="whitespace-pre-wrap break-words"
                          >
                            {text}
                          </li>
                        ))}
                      </ul>
                    </div>
                  ))}
                  {snapshot.savedHere && (
                    <details className="border-t border-border/50 pt-2">
                      <summary className="context-row-label cursor-pointer text-xs font-medium">
                        Saved from this conversation (
                        {snapshot.savedHere.length})
                      </summary>
                      {snapshot.savedHere.length ? (
                        <ul className="mt-2 space-y-2">
                          {snapshot.savedHere.map((fact) => (
                            <li key={fact.key} className="break-words">
                              <span className="me-2 text-xs text-muted-foreground">
                                {fact.scope}
                              </span>
                              {fact.text}
                            </li>
                          ))}
                        </ul>
                      ) : (
                        <p className="mt-2 text-xs text-muted-foreground">
                          No current memories were last saved by this
                          conversation.
                        </p>
                      )}
                    </details>
                  )}
                  {snapshot.rawText && (
                    <pre className="whitespace-pre-wrap break-words text-xs">
                      {snapshot.rawText}
                    </pre>
                  )}
                  {!snapshot.groups.length &&
                    !snapshot.rawText &&
                    !snapshot.omitted && (
                      <p className="text-xs text-muted-foreground">
                        No saved memories for this conversation yet.
                      </p>
                    )}
                  {!!snapshot.omitted && (
                    <p className="text-xs text-muted-foreground">
                      {snapshot.omitted === 1
                        ? "1 saved memory was left out"
                        : `${snapshot.omitted} saved memories were left out`}{" "}
                      because of the context limit.
                    </p>
                  )}
                </>
              )}
            </>
          )}
        </div>
      )}
    </details>
  );
}
