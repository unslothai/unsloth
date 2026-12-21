// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { requestJumpToMessage } from "@/components/assistant-ui/message-jump";
import { sandboxSessionIdFor } from "@/components/assistant-ui/sandbox-files";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { SurfaceHeader } from "@/features/browser/surface-tab";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import {
  ArrowUpRight01Icon,
  BubbleChatIcon,
  FileDiffIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { useEffect, useState } from "react";
import { CodeSourceView } from "@/components/code-source-view";
import type { ChatFile } from "../lib/chat-files";
import { type EditedFile, chatEdits, unifiedDiff } from "../lib/chat-edits";
import { useChatActive } from "../runtime-provider";
import { useChatEdits, useEditsStore } from "../stores/chat-edits-store";
import { CHAT_FILE_ICON_BUTTON, ChatFileIcon } from "./chat-file-icon";
import { openEditedFile, useFilesProjectId } from "./chat-files-menu";

/** Outside a project edits land in the chat's own folder, which Files already lists. */
export function EditsBridge() {
  const projectId = useFilesProjectId();
  // A string, so streamed text that adds no edit does not re-render.
  const serialized = useAuiState(({ thread }) => {
    if (!projectId) return "[]";
    const live = thread.isRunning ? thread.messages.at(-1) : undefined;
    return JSON.stringify(
      chatEdits(
        thread.messages,
        sandboxSessionIdFor(undefined, projectId) ?? "",
        live,
      ),
    );
  });
  // Compare keeps this runtime mounted behind it; its hidden chat's edits must not show there.
  const shown = useChatActive();
  useEffect(() => {
    useEditsStore.setState({
      files: shown ? (JSON.parse(serialized) as EditedFile[]) : [],
    });
  }, [serialized, shown]);
  useEffect(() => () => useEditsStore.setState({ files: [] }), []);
  return null;
}

/** The chat runtime's edits, fed to the Edits view. */
export function EditsPanel() {
  const projectId = useFilesProjectId();
  const t = useT();
  return (
    <EditsView
      files={useChatEdits()}
      onOpen={(file) => {
        if (!projectId) return;
        openEditedFile(projectId, file, "changes").catch(() =>
          toast.error(
            t("browser.surfaces.editsOpenFailed", { name: file.name }),
          ),
        );
      }}
      onShow={(file) => {
        const last = file.edits.at(-1);
        if (last) requestJumpToMessage(last.messageId);
      }}
    />
  );
}

// Beyond this a file's inline diff stops; its tab shows the rest.
const MAX_INLINE_LINES = 400;

function Counts({
  added,
  removed,
  className,
}: { added: number; removed: number; className?: string }) {
  return (
    <span className={cn("shrink-0 text-xs tabular-nums", className)}>
      <span className="text-emerald-700 dark:text-emerald-400">+{added}</span>{" "}
      <span className="text-red-700 dark:text-red-400">−{removed}</span>
    </span>
  );
}

function RowAction({
  icon,
  label,
  onClick,
}: { icon: IconSvgElement; label: string; onClick: () => void }) {
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          onClick={onClick}
          className={CHAT_FILE_ICON_BUTTON}
        >
          <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
        </button>
      </TooltipPrimitive.Trigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

/** The file's edits as the file tab shows them, without the ---/+++ header lines. */
function inlineDiff(file: EditedFile): { code: string; hidden: number } {
  const lines = unifiedDiff(file).split("\n").slice(2);
  return {
    code: lines.slice(0, MAX_INLINE_LINES).join("\n"),
    hidden: Math.max(0, lines.length - MAX_INLINE_LINES),
  };
}

function InlineDiff({
  file,
  onOpen,
}: { file: EditedFile; onOpen: () => void }) {
  const t = useT();
  const { code, hidden } = inlineDiff(file);
  return (
    <div className="mx-1 mt-0.5 mb-2 flex flex-col gap-1" data-edits-diff="">
      <div className="max-h-80 overflow-auto rounded-xl bg-muted/50 px-4 py-3">
        <CodeSourceView
          code={code}
          language="diff"
          className="h-auto overflow-visible"
        />
      </div>
      {hidden > 0 ? (
        <button
          type="button"
          onClick={onOpen}
          className="self-start cursor-pointer rounded-full px-2.5 py-1 text-xs text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
        >
          {t("chatExtras.edits.more", { count: hidden })}
        </button>
      ) : null}
    </div>
  );
}

/** As a sandbox file, so the row draws the same type icon as the chat's own Files list. */
function asChatFile(file: EditedFile): ChatFile {
  return {
    id: file.path,
    name: file.name,
    kind: "file",
    messageId: null,
    prompt: null,
  };
}

function FileRow({
  file,
  onOpen,
  onShow,
}: { file: EditedFile; onOpen: () => void; onShow: () => void }) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const dot = file.name.lastIndexOf(".");
  return (
    <li className="flex flex-col" data-edits-file={file.path}>
      <div className="group/row relative flex items-center rounded-md transition-colors hover:bg-accent">
        <button
          type="button"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
          title={t(
            file.created
              ? "chatExtras.edits.added"
              : "chatExtras.edits.modified",
          )}
          className="flex min-h-menu-row min-w-0 flex-1 cursor-pointer items-center gap-2.5 rounded-md px-3 py-2 text-start focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring focus-visible:outline-none"
        >
          <ChatFileIcon file={asChatFile(file)} />
          <span
            dir="auto"
            className="min-w-0 flex-1 truncate text-sm"
            title={file.path}
          >
            {file.dir ? (
              <span className="text-muted-foreground">{file.dir}/</span>
            ) : null}
            {dot > 0 ? file.name.slice(0, dot) : file.name}
            {dot > 0 ? (
              <span className="text-muted-foreground">
                {file.name.slice(dot)}
              </span>
            ) : null}
          </span>
          <Counts
            added={file.added}
            removed={file.removed}
            className="[@media(hover:hover)]:group-focus-within/row:invisible [@media(hover:hover)]:group-hover/row:invisible"
          />
        </button>
        <div className="absolute inset-y-0 end-1.5 flex items-center opacity-0 transition-opacity group-focus-within/row:opacity-100 group-hover/row:opacity-100 [@media(any-pointer:coarse)]:static [@media(any-pointer:coarse)]:opacity-100">
          <RowAction
            icon={BubbleChatIcon}
            label={t("chatExtras.edits.showInChat")}
            onClick={onShow}
          />
          <RowAction
            icon={ArrowUpRight01Icon}
            label={t("chatExtras.edits.openFile")}
            onClick={onOpen}
          />
        </div>
      </div>
      {open ? <InlineDiff file={file} onOpen={onOpen} /> : null}
    </li>
  );
}

/** Edits from plain data: one row per changed file with its +/− counts and an inline diff. */
export function EditsView({
  files,
  onOpen,
  onShow,
}: {
  files: readonly EditedFile[];
  onOpen: (file: EditedFile) => void;
  onShow: (file: EditedFile) => void;
}) {
  const t = useT();
  if (files.length === 0) {
    return (
      <div className="flex size-full items-center justify-center p-6 text-center text-sm text-muted-foreground">
        {t("browser.surfaces.editsEmpty")}
      </div>
    );
  }
  const added = files.reduce((sum, file) => sum + file.added, 0);
  const removed = files.reduce((sum, file) => sum + file.removed, 0);
  return (
    <div className="flex size-full min-h-0 flex-col bg-background">
      <SurfaceHeader
        icon={FileDiffIcon}
        title={t("browser.surfaces.edits")}
        subtitle={t("chatExtras.edits.note")}
        meta={
          <span className="flex items-center gap-2">
            {files.length === 1
              ? t("chatExtras.edits.filesOne")
              : t("chatExtras.edits.files", { count: files.length })}
            <Counts added={added} removed={removed} />
          </span>
        }
      />
      <ul className="flex min-h-0 flex-1 flex-col overflow-y-auto px-2 py-2">
        {files.map((file) => (
          <FileRow
            key={file.path}
            file={file}
            onOpen={() => onOpen(file)}
            onShow={() => onShow(file)}
          />
        ))}
      </ul>
    </div>
  );
}
