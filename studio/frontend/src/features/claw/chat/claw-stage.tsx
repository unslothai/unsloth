// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAui, useAuiState } from "@assistant-ui/react";
import { Calendar03Icon, HardDriveIcon, Note01Icon } from "@hugeicons/core-free-icons";
import { SlothIcon } from "@/features/claw/sloth-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type ReactElement,
  type ReactNode,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
} from "react";
import { Spinner } from "@/components/ui/spinner";
import { useIsAccountOwner } from "@/features/auth";
import { useBrowserPanelAvailable } from "@/features/browser";
import { ChatSkillsDialog, syncShownThreadScroll } from "@/features/chat";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { ClawBrowserHost } from "../browser/claw-browser-host";
import { showClawThread } from "../claw-attachments";
import { type ClawThread, ClawThreadContext } from "../claw-thread-context";
import { useClawStore } from "../store";
import { ClawStoppedStand } from "./claw-composer";
import { useClawAnswering } from "./claw-queue";
import { ClawSetupCard } from "./claw-setup-card";
import { ClawSidePanel } from "./claw-side-panel";
import { useClawView } from "./use-claw-view";

export const CLAW_PANE_TOP =
  "pt-[calc(var(--studio-content-top-inset,0px)+var(--studio-chat-header-height,48px)+1.75rem)]";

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
  const panelOpen = useClawStore((state) => state.panelOpen);
  const skillsOpen = useClawStore((state) => state.skillsOpen);
  const panelAvailable = useBrowserPanelAvailable();
  useEffect(() => (threadId ? showClawThread(threadId) : undefined), [threadId]);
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
    };
  }, [threadId, status?.thread_id, status?.name, status?.running, t]);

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
      <div className="relative flex min-h-0 min-w-0 flex-1 basis-0">
      <div className="relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col" data-claw-stage={pane}>
        {panelAvailable && status?.running ? <ClawBrowserHost /> : null}
        <div ref={chatColumn} className="relative flex min-h-0 min-w-0 flex-1 basis-0 flex-col">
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
            <div className={cn("flex flex-1 flex-col items-center justify-between gap-6 px-4 pb-4", CLAW_PANE_TOP)}>
              <div className="w-full pt-[14vh]">
                <ClawGreeting running={false} />
              </div>
              <div className="w-full">
                <ClawStoppedStand />
              </div>
            </div>
          )}
        </div>
      </div>
      {(panelOpen || pane !== "chat") && status !== null ? <ClawSidePanel /> : null}
      {skillsOpen ? (
        <ChatSkillsDialog open={true} onOpenChange={(open) => useClawStore.setState({ skillsOpen: open })} />
      ) : null}
      </div>
    </ClawThreadContext.Provider>
  );
}

function ClawEmptyState(): ReactElement | null {
  const aui = useAui();
  const empty = useAuiState(({ thread }) => thread.isEmpty && !thread.isLoading);
  const status = useClawStore((state) => state.status);
  const sending = (useClawAnswering()?.sends.length ?? 0) > 0;
  const running = Boolean(status?.running);
  if (!empty || sending || !status?.thread_id) return null;
  return (
    <div
      className={cn(
        "pointer-events-none absolute inset-x-0 top-0 bottom-[calc(140px*var(--ui-space-scale,1))] flex flex-col items-center justify-center gap-5 px-6",
        CLAW_PANE_TOP,
      )}
      data-claw-empty=""
    >
      <ClawGreeting
        running={running}
        onExample={(example) => {
          aui.composer().setText(example);
          document.querySelector<HTMLTextAreaElement>(".aui-composer-input")?.focus();
        }}
      />
    </div>
  );
}

function ClawGreeting({
  running,
  onExample,
}: {
  running: boolean;
  onExample?: (example: string) => void;
}): ReactElement {
  const t = useT();
  const status = useClawStore((state) => state.status);
  const name = status?.name || t("claw.defaultName");
  const examples = [
    { icon: Calendar03Icon, text: t("claw.empty.example1") },
    { icon: Note01Icon, text: t("claw.empty.example2") },
    { icon: HardDriveIcon, text: t("claw.empty.example3") },
  ];
  return (
    <div className="flex w-full flex-col items-center gap-8">
      <div className="flex max-w-xl flex-col items-center gap-2 text-center">
        <span className="mb-2 flex size-12 items-center justify-center rounded-2xl bg-muted text-foreground/70">
          <HugeiconsIcon icon={SlothIcon} strokeWidth={1.75} className="size-6" />
        </span>
        <h2 className="font-heading text-2xl tracking-[-0.02em]">{name}</h2>
        <p className="text-sm text-muted-foreground">{t("claw.setup.intro")}</p>
      </div>
      {running && onExample ? (
        <div className="pointer-events-auto grid w-full max-w-2xl gap-2 sm:grid-cols-3">
          {examples.map((example) => (
            <button
              key={example.text}
              type="button"
              onClick={() => onExample(example.text)}
              className="flex cursor-pointer flex-col gap-3 rounded-2xl bg-muted/80 p-4 text-left text-sm text-foreground/85 transition-colors hover:bg-muted hover:text-foreground dark:bg-muted/50"
            >
              <HugeiconsIcon icon={example.icon} strokeWidth={1.75} className="size-4 text-muted-foreground" />
              {example.text}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}
