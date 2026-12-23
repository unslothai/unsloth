// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAuiState } from "@assistant-ui/react";
import {
  type ReactElement,
  type ReactNode,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { TraceExpandedContext } from "@/components/assistant-ui/trace-expanded";
import { Spinner } from "@/components/ui/spinner";
import { useIsAccountOwner } from "@/features/auth";
import { useBrowserPanelAvailable } from "@/features/browser";
import { ChatSkillsDialog, syncShownThreadScroll } from "@/features/chat";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ClawBrowserHost } from "../browser/claw-browser-host";
import { showClawThread } from "../claw-attachments";
import { type ClawThread, ClawThreadContext } from "../claw-thread-context";
import { markClawIntroSeen } from "../api";
import { refreshClawStatus, useClawStore, usesClawEvents } from "../store";
import { ClawStoppedStand } from "./claw-composer";
import { ClawGreeting } from "./claw-greeting";
import { useClawAnswering } from "./claw-queue";
import { ClawSetupCard } from "./claw-setup-card";
import { ClawSidePanel, useTogglePanel } from "./claw-side-panel";
import { useSummaryPopup } from "./panel-room";
import { useClawView } from "./use-claw-view";

export const CLAW_PANE_TOP =
  "pt-[calc(var(--studio-content-top-inset,0px)+var(--studio-chat-header-height,48px)+1.75rem)]";
const CLAW_GREETING_TOP =
  "pt-[calc(var(--studio-content-top-inset,0px)+var(--studio-chat-header-height,48px)+var(--claw-identity-overhang)+var(--spacing)*6)]";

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
  useSummaryPopup(pane);
  const { shown: summaryShown, popup, toggle: toggleSummary } = useTogglePanel();
  const skillsOpen = useClawStore((state) => state.skillsOpen);
  const skillKey = useClawStore((state) => state.skillKey);
  const panelAvailable = useBrowserPanelAvailable();
  useEffect(() => (threadId ? showClawThread(threadId) : undefined), [threadId]);
  // Started from a terminal while no stream was open.
  useEffect(() => {
    if (!usesClawEvents(useClawStore.getState().status)) void refreshClawStatus();
  }, []);
  const chatColumn = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    syncShownThreadScroll(chatColumn.current);
  }, []);
  const value = useMemo<ClawThread | null>(() => {
    if (!threadId) return null;
    const current = threadId === status?.thread_id;
    return {
      threadId,
      current,
      readOnly: !current,
      name: status?.name || t("claw.defaultName"),
      running: Boolean(status?.running),
      bubbles: status?.chat_view !== "advanced",
    };
  }, [threadId, status?.thread_id, status?.name, status?.running, status?.chat_view, t]);

  if (!isOwner) {
    return (
      <div className={cn("flex flex-1 items-center justify-center px-6 text-center text-ui-15 text-muted-foreground", CLAW_PANE_TOP)}>
        {t("claw.ownerOnly")}
      </div>
    );
  }
  const setup = status !== null && !status.configured && !status.running;
  return (
    <ClawThreadContext.Provider value={value}>
    <TraceExpandedContext.Provider value={Boolean(status?.expand_thinking)}>
      <div className="relative flex min-h-0 min-w-0 flex-1 basis-0">
      <div className="relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col" data-claw-stage={pane}>
        {panelAvailable && status?.running ? <ClawBrowserHost /> : null}
        <div
          ref={chatColumn}
          className="relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col"
          onPointerDown={popup ? toggleSummary : undefined}
        >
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
          ) : (
            <div className={cn("flex flex-1 flex-col items-center justify-between gap-6 px-4 pb-4", CLAW_GREETING_TOP)}>
              <ClawGreeting running={false} intro={Boolean(status?.intro)} />
              <div className="w-full">
                <ClawStoppedStand />
              </div>
            </div>
          )}
        </div>
      </div>
      {summaryShown && status !== null ? <ClawSidePanel /> : null}
      {skillsOpen ? (
        <ChatSkillsDialog
          open={true}
          startSkill={skillKey}
          onOpenChange={(open) => useClawStore.setState({ skillsOpen: open, skillKey: null })}
        />
      ) : null}
      </div>
    </TraceExpandedContext.Provider>
    </ClawThreadContext.Provider>
  );
}

const ABOVE_BOX_PX = 8;

function ClawEmptyState(): ReactElement | null {
  const empty = useAuiState(({ thread }) => thread.isEmpty && !thread.isLoading);
  const status = useClawStore((state) => state.status);
  const sending = (useClawAnswering()?.sends.length ?? 0) > 0;
  const [dragging, setDragging] = useState(false);
  useEffect(() => {
    if (!dragging) return;
    const done = () => setDragging(false);
    window.addEventListener("pointermove", done);
    return () => window.removeEventListener("pointermove", done);
  }, [dragging]);
  const shown = empty && !sending && Boolean(status?.thread_id);
  useEffect(() => {
    useClawStore.setState({ emptyChat: shown });
    return () => useClawStore.setState({ emptyChat: false });
  }, [shown]);
  const threadId = status?.thread_id ?? null;
  const due = shown && Boolean(status?.intro);
  const introIn = useClawStore((state) => state.introIn);
  const intro = due || (introIn !== null && introIn === threadId);
  useEffect(() => {
    if (!due) return;
    useClawStore.setState({ introIn: threadId });
    void markClawIntroSeen().then(refreshClawStatus, () => undefined);
  }, [due, threadId]);
  const layer = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = layer.current;
    const dock = el?.parentElement?.querySelector<HTMLElement>(".aui-thread-composer-dock");
    if (!shown || !el || !dock) return;
    const overflow = () => Math.max(0, el.scrollHeight - el.clientHeight);
    let first = true;
    const fit = () => {
      const before = overflow();
      const top = el.scrollTop;
      el.style.bottom = `${dock.offsetHeight + ABOVE_BOX_PX}px`;
      if (!first) el.scrollTop = top + overflow() - before;
      first = false;
    };
    fit();
    const observer = new ResizeObserver(fit);
    observer.observe(dock);
    return () => observer.disconnect();
  }, [shown]);
  if (!shown) return null;
  return (
    <div
      ref={layer}
      className={cn(
        "absolute inset-x-0 top-0 bottom-[calc(140px*var(--ui-space-scale,1))] overflow-y-auto px-[calc(31px*var(--ui-space-scale,1))] pb-4 [scrollbar-width:none]! [&::-webkit-scrollbar]:hidden!",
        CLAW_GREETING_TOP,
        dragging && "pointer-events-none",
      )}
      onDragEnter={() => setDragging(true)}
      data-claw-empty=""
    >
      <ClawGreeting running={Boolean(status?.running)} intro={intro} />
    </div>
  );
}
