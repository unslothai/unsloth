// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAui, useAuiState } from "@assistant-ui/react";
import { type ReactElement, type ReactNode, Suspense, lazy, useEffect, useMemo } from "react";
import { Spinner } from "@/components/ui/spinner";
import { useIsAccountOwner } from "@/features/auth";
import { useBrowserPanelAvailable } from "@/features/browser";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ClawBrowserHost } from "../browser/claw-browser-host";
import { showClawThread } from "../claw-attachments";
import { type ClawThread, ClawThreadContext } from "../claw-thread-context";
import { useClawStore } from "../store";
import { ClawSetupCard } from "./claw-setup-card";
import { useClawView } from "./use-claw-view";

const ClawJobsPane = lazy(() =>
  import("../jobs/claw-jobs-pane").then((module) => ({ default: module.ClawJobsPane })),
);
const ClawMemoryPane = lazy(() =>
  import("../memory/claw-memory-pane").then((module) => ({ default: module.ClawMemoryPane })),
);
const ClawSettingsPane = lazy(() =>
  import("../settings/claw-settings-pane").then((module) => ({ default: module.ClawSettingsPane })),
);

/** Below the claw's two-row header, which overlays the page as Chat's header does. */
export const CLAW_PANE_TOP =
  "pt-[calc(var(--studio-content-top-inset,0px)+var(--studio-chat-header-height,48px)+0.75rem)]";

/** The Claw window around Studio's Thread: the claw's tabs share the chat's place (the Thread stays
 * mounted behind the other tabs, so a live reply keeps streaming), and the chat components learn
 * they show a claw thread. */
export function ClawStage({
  threadId,
  children,
}: {
  threadId?: string;
  children: ReactNode;
}): ReactElement {
  const t = useT();
  const isOwner = useIsAccountOwner();
  const status = useClawStore((state) => state.status);
  const unavailable = useClawStore((state) => state.unavailable);
  const { pane } = useClawView();
  const panelAvailable = useBrowserPanelAvailable();
  useEffect(() => (threadId ? showClawThread(threadId) : undefined), [threadId]);
  const value = useMemo<ClawThread | null>(() => {
    if (!threadId) return null;
    const current = threadId === status?.thread_id;
    return {
      threadId,
      current,
      readOnly: !current,
      name: status?.name || t("claw.defaultName"),
      running: Boolean(status?.running),
    };
  }, [threadId, status?.thread_id, status?.name, status?.running, t]);

  if (!isOwner) {
    return (
      <div className={cn("flex flex-1 items-center justify-center px-6 text-center text-ui-15 text-muted-foreground", CLAW_PANE_TOP)}>
        {t("claw.ownerOnly")}
      </div>
    );
  }
  const chatTab = pane === "chat";
  const setup = status !== null && !status.configured && !status.running;
  return (
    <ClawThreadContext.Provider value={value}>
      <div className="relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col" data-claw-stage={pane}>
        {/* The claw's browser tools run in this window's browser panel while it can show one. */}
        {panelAvailable && status?.running ? <ClawBrowserHost /> : null}
        <div className={cn("relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col", !chatTab && "hidden")}>
          {status === null ? (
            <div className={cn("flex flex-1 items-center justify-center", CLAW_PANE_TOP)}>
              {unavailable ? (
                <p className="text-ui-15 text-muted-foreground">{t("claw.unavailable")}</p>
              ) : (
                <Spinner className="size-5" />
              )}
            </div>
          ) : setup ? (
            <ClawSetupCard />
          ) : value ? (
            <>
              {children}
              <ClawEmptyState />
            </>
          ) : null}
        </div>
        {chatTab ? null : (
          <div className={cn("flex min-h-0 flex-1 basis-0 flex-col overflow-y-auto", CLAW_PANE_TOP)}>
            <Suspense
              fallback={
                <div className="flex flex-1 items-center justify-center">
                  <Spinner className="size-5" />
                </div>
              }
            >
              {pane === "jobs" ? <ClawJobsPane /> : pane === "memory" ? <ClawMemoryPane /> : <ClawSettingsPane />}
            </Suspense>
          </div>
        )}
      </div>
    </ClawThreadContext.Provider>
  );
}

/** An empty current conversation: who the claw is, and something to start with. */
function ClawEmptyState(): ReactElement | null {
  const t = useT();
  const aui = useAui();
  const empty = useAuiState(({ thread }) => thread.isEmpty && !thread.isLoading);
  const status = useClawStore((state) => state.status);
  const running = Boolean(status?.running);
  if (!empty || !status?.thread_id) return null;
  const examples = [t("claw.empty.example1"), t("claw.empty.example2"), t("claw.empty.example3")];
  return (
    <div
      className={cn(
        "pointer-events-none absolute inset-x-0 top-0 bottom-[calc(140px*var(--ui-space-scale,1))] flex flex-col items-center justify-center gap-5 px-6",
        CLAW_PANE_TOP,
      )}
      data-claw-empty=""
    >
      <div className="flex flex-col items-center gap-2 text-center">
        <h2 className="font-heading text-ui-26 font-semibold tracking-[-0.02em]">
          {status.name || t("claw.defaultName")}
        </h2>
        <p className="text-ui-15 text-muted-foreground">{t("claw.empty.title")}</p>
      </div>
      {running ? (
        <div className="pointer-events-auto flex w-full max-w-xl flex-col gap-2">
          {examples.map((example) => (
            <button
              key={example}
              type="button"
              onClick={() => {
                aui.composer().setText(example);
                document.querySelector<HTMLTextAreaElement>(".aui-composer-input")?.focus();
              }}
              className="rounded-xl bg-muted/60 px-4 py-2.5 text-left text-ui-14 text-foreground/85 transition-colors hover:bg-muted"
            >
              {example}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}
