// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { sandboxSessionIdFor } from "@/components/assistant-ui/sandbox-files";
import { sandboxUploadListeners } from "@/components/assistant-ui/sandbox-upload";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import { MoreHorizontalIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { type ReactNode, useEffect, useMemo, useState } from "react";
import { getNetChanges } from "../api/chat-api";
import { useChatProjects } from "../hooks/use-chat-projects";
import {
  type FoundEdit,
  editsByFile,
  editsOfTurn,
  foundEdits,
  replyIds,
  withNetChanges,
} from "../lib/chat-edits";
import { stableList } from "../lib/stable-list";
import { useChatActive } from "../runtime-provider";
import { useEditsStore } from "../stores/chat-edits-store";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import { CHAT_FILE_ICON_BUTTON } from "./chat-file-icon";
import {
  useFilesProjectId,
  useFilesProjectTurns,
  withCutOffNote,
} from "./chat-files-menu";
import { useChatTasks } from "./task-controls";

// The server finishes a comparison even if nobody waits for it, so only one is asked for at a time.
let comparing: Promise<void> | undefined;

export function EditsBridge() {
  const projectId = useFilesProjectId();
  const remoteId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const activeThreadId = useChatRuntimeStore((state) => state.activeThreadId);
  const threadId = remoteId ?? activeThreadId ?? "";
  const session = sandboxSessionIdFor(threadId || undefined, projectId) ?? "";
  const [stable] = useState(() => stableList<FoundEdit>());
  const found = useAuiState(({ thread }) => {
    const live = thread.isRunning ? thread.messages.at(-1) : undefined;
    return stable(session ? foundEdits(thread.messages, live) : []);
  });
  const shown = useChatActive();
  const { projects } = useChatProjects();
  const { folder, unmarkedFolder } = projects.find(({ id }) => id === projectId) ?? {};
  // A command can change an edited file too, so ask again after every finished call.
  const finished = useAuiState(({ thread }) =>
    thread.isRunning
      ? (thread.messages.at(-1)?.content ?? []).filter(
          (part) => part.type === "tool-call" && part.result !== undefined,
        ).length
      : 0,
  );
  const turns = useFilesProjectTurns();
  // The user can put a file back too, with an upload or in another app.
  const [returns, setReturns] = useState(0);
  useEffect(() => {
    const listener = () => setReturns((count) => count + 1);
    sandboxUploadListeners.add(listener);
    window.addEventListener("focus", listener);
    return () => {
      sandboxUploadListeners.delete(listener);
      window.removeEventListener("focus", listener);
    };
  }, []);
  const running = useChatTasks()
    .filter(({ state }) => state === "running")
    .map(({ id }) => id)
    .join();
  const files = useMemo(
    () => (shown ? editsByFile(found, session, folder, unmarkedFolder) : []),
    [found, session, shown, folder, unmarkedFolder],
  );
  const turnId = files[0]?.edits.at(-1)?.turnId;
  const reply = useAuiState(({ thread }) =>
    turnId === undefined ? "" : replyIds(thread.messages, turnId).join("\n"),
  );
  // biome-ignore lint/correctness/useExhaustiveDependencies: finished, turns, returns and running only ask again
  useEffect(() => {
    const listed = {
      files,
      latest: turnId === undefined ? [] : editsOfTurn(files, turnId),
      session,
      folder,
      threadId,
    };
    // This chat keeps its last answer until the next one, so an undone edit does not flash up.
    if (!files.length || useEditsStore.getState().threadId !== threadId)
      useEditsStore.setState(listed);
    if (turnId === undefined) return;
    let current = true;
    const latestReply = { turn_id: turnId, ids: reply.split("\n") };
    const compare = async () => {
      if (!current) return;
      const net = await getNetChanges(threadId, files, latestReply).catch(() => null);
      if (!current) return;
      useEditsStore.setState(
        net
          ? {
              ...listed,
              files: withNetChanges(files, net.files.map(withCutOffNote)),
              latest: withNetChanges(listed.latest, net.latest.map(withCutOffNote)),
            }
          : listed,
      );
    };
    comparing = comparing ? comparing.then(compare, compare) : compare();
    return () => {
      current = false;
    };
  }, [files, turnId, reply, session, threadId, folder, finished, turns, returns, running]);
  useEffect(() => () => useEditsStore.setState({ files: [], latest: [] }), []);
  return null;
}

export function Counts({
  added,
  removed,
  zeros = false,
  className,
}: { added: number; removed: number; zeros?: boolean; className?: string }) {
  const locale = useLocale();
  if (!added && !removed) return null;
  return (
    <span dir="ltr" className={cn("shrink-0 text-xs tabular-nums", className)}>
      {added || zeros ? (
        <span className="text-emerald-700 dark:text-emerald-400">
          +{added.toLocaleString(locale)}
        </span>
      ) : null}
      {(added && removed) || zeros ? " " : null}
      {removed || zeros ? (
        <span className="text-red-700 dark:text-red-400">
          −{removed.toLocaleString(locale)}
        </span>
      ) : null}
    </span>
  );
}

export function RowAction({
  icon,
  label,
  pressed,
  busy,
  onClick,
}: {
  icon: IconSvgElement;
  label: string;
  pressed?: boolean;
  busy?: boolean;
  onClick: () => void;
}) {
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          aria-pressed={pressed}
          aria-busy={busy}
          onClick={onClick}
          className={cn(
            CHAT_FILE_ICON_BUTTON,
            "aria-pressed:bg-accent aria-pressed:text-foreground",
          )}
        >
          <HugeiconsIcon
            icon={icon}
            strokeWidth={1.75}
            className={cn("size-4", busy && "animate-spin")}
          />
        </button>
      </TooltipPrimitive.Trigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

export function MenuIcon({ icon }: { icon: IconSvgElement }) {
  return <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-icon" />;
}

export function MoreMenu({
  children,
  className,
  onOpenChange,
}: {
  children: ReactNode;
  className?: string;
  onOpenChange?: (open: boolean) => void;
}) {
  const t = useT();
  return (
    <DropdownMenu onOpenChange={onOpenChange}>
      <DropdownMenuTrigger asChild={true}>
        <button
          type="button"
          aria-label={t("browser.more")}
          className={cn(CHAT_FILE_ICON_BUTTON, className)}
        >
          <HugeiconsIcon
            icon={MoreHorizontalIcon}
            strokeWidth={1.75}
            className="size-4"
          />
        </button>
      </DropdownMenuTrigger>
      <DropdownMenuContent
        align="end"
        sideOffset={4}
        className="browser-menu library-actions-menu w-56"
      >
        {children}
      </DropdownMenuContent>
    </DropdownMenu>
  );
}
