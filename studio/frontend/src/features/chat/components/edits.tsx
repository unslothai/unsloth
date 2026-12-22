// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { findChatOutputTarget } from "@/components/assistant-ui/chat-output-target";
import { requestJumpToMessage } from "@/components/assistant-ui/message-jump";
import { sandboxSessionIdFor } from "@/components/assistant-ui/sandbox-files";
import { Tooltip, TooltipContent } from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { SegmentedControl } from "@/components/segmented-control";
import { ContractArrowsIcon, ExpandArrowsIcon } from "@/lib/expand-icons";
import { titleWhenCut } from "@/lib/title-when-cut";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import { ArrowUpRight01Icon, BubbleChatIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { Tooltip as TooltipPrimitive } from "radix-ui";
import { useEffect, useState } from "react";
import { DiffView } from "@/components/diff-view";
import type { ChatFile } from "../lib/chat-files";
import {
  type EditedFile,
  chatEdits,
  editsOfMessage,
  unifiedDiff,
} from "../lib/chat-edits";
import { useChatActive } from "../runtime-provider";
import { useChatEdits, useEditsStore } from "../stores/chat-edits-store";
import { CHAT_FILE_ICON_BUTTON, ChatFileIcon } from "./chat-file-icon";
import { openEditedFile, useFilesProjectId } from "./chat-files-menu";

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
        if (!last) return;
        // An edit's id is its message's, then its call's.
        const toolCallId = last.id.slice(last.messageId.length + 1);
        requestJumpToMessage(last.messageId, (message) =>
          findChatOutputTarget(message, {
            partIndex: -1,
            toolCallId,
            edited: true,
          }),
        );
      }}
    />
  );
}

const MAX_INLINE_LINES = 400;

/** A side shows only when something changed on it: a new file reads +41, not +41 −0. */
export function Counts({
  added,
  removed,
  className,
}: { added: number; removed: number; className?: string }) {
  if (!added && !removed) return null;
  return (
    <span className={cn("shrink-0 text-xs tabular-nums", className)}>
      {added ? (
        <span className="text-emerald-700 dark:text-emerald-400">+{added}</span>
      ) : null}
      {added && removed ? " " : null}
      {removed ? (
        <span className="text-red-700 dark:text-red-400">−{removed}</span>
      ) : null}
    </span>
  );
}

export function RowAction({
  icon,
  label,
  pressed,
  onClick,
}: {
  icon: IconSvgElement;
  label: string;
  pressed?: boolean;
  onClick: () => void;
}) {
  return (
    <Tooltip>
      <TooltipPrimitive.Trigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          aria-pressed={pressed}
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

function InlineDiff({
  file,
  onOpen,
}: { file: EditedFile; onOpen: () => void }) {
  const t = useT();
  const diff = unifiedDiff(file);
  const hidden = diff.split("\n").length - 2 - MAX_INLINE_LINES;
  return (
    <div className="mt-0.5 mb-2 flex flex-col gap-1" data-edits-diff="">
      <div className="max-h-96 overflow-auto rounded-sm bg-muted/50">
        <DiffView
          diff={diff}
          name={file.name}
          maxRows={MAX_INLINE_LINES}
          className="py-0"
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
  open,
  onToggle,
  onOpen,
  onShow,
}: {
  file: EditedFile;
  open: boolean;
  onToggle: () => void;
  onOpen: () => void;
  onShow: () => void;
}) {
  const t = useT();
  const dot = file.name.lastIndexOf(".");
  return (
    <li className="flex flex-col" data-edits-file={file.path}>
      <div className="group/row relative flex items-center rounded-full transition-colors hover:bg-accent">
        <button
          type="button"
          aria-expanded={open}
          onClick={onToggle}
          onMouseEnter={titleWhenCut(file.path)}
          className="group/open peer flex min-h-menu-row min-w-0 flex-1 cursor-pointer items-center gap-2.5 rounded-full px-3 py-2 text-start focus-visible:ring-1 focus-visible:ring-inset focus-visible:ring-ring focus-visible:outline-none [@media(hover:hover)]:group-hover/row:pe-[calc(68px*var(--ui-space-scale,1))] [@media(hover:hover)]:focus-visible:pe-[calc(68px*var(--ui-space-scale,1))]"
        >
          <ChatFileIcon file={asChatFile(file)} />
          <span dir="auto" className="min-w-0 flex-1 truncate text-sm">
            {dot > 0 ? file.name.slice(0, dot) : file.name}
            {dot > 0 ? (
              <span className="text-muted-foreground">
                {file.name.slice(dot)}
              </span>
            ) : null}
            {/* After the name: a long folder is what truncates. */}
            {file.dir ? (
              <span className="ms-2 text-xs text-muted-foreground">
                {file.dir}
              </span>
            ) : null}
          </span>
          <Counts
            added={file.added}
            removed={file.removed}
            className="[@media(hover:hover)]:group-focus-visible/open:hidden [@media(hover:hover)]:group-hover/row:hidden"
          />
        </button>
        <div className="absolute inset-y-0 end-1.5 flex items-center rounded-full bg-accent opacity-0 transition-opacity peer-focus-visible:opacity-100 focus-within:opacity-100 group-hover/row:opacity-100 [@media(any-pointer:coarse)]:static [@media(any-pointer:coarse)]:bg-transparent [@media(any-pointer:coarse)]:opacity-100">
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

export function EditsView({
  files: all,
  onOpen,
  onShow,
}: {
  files: readonly EditedFile[];
  onOpen: (file: EditedFile) => void;
  onShow: (file: EditedFile) => void;
}) {
  const t = useT();
  const [latestOnly, setLatestOnly] = useState(false);
  const [toggled, setToggled] = useState<Record<string, boolean>>({});
  // Newest change first, so the first file's last edit names the latest reply that edited.
  const latest = all[0]?.edits.at(-1)?.messageId;
  const several = all.some((file) =>
    file.edits.some((edit) => edit.messageId !== latest),
  );
  const files =
    latestOnly && several && latest ? editsOfMessage(all, latest) : all;
  // A lone file has nothing to choose between: its diff is already open.
  const isOpen = (path: string) => toggled[path] ?? files.length === 1;
  const anyOpen = files.some((file) => isOpen(file.path));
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
      <div
        className="flex h-[calc(44px*var(--ui-space-scale,1))] shrink-0 items-center gap-2 ps-3 pe-4 pt-2"
        title={t("chatExtras.edits.note")}
      >
        {several ? (
          <SegmentedControl
            value={latestOnly ? "latest" : "all"}
            options={[
              { value: "all", label: t("chatExtras.edits.allEdits") },
              { value: "latest", label: t("chatExtras.edits.latestReply") },
            ]}
            onValueChange={(value) => setLatestOnly(value === "latest")}
            ariaLabel={t("browser.surfaces.edits")}
            size="compact"
            className="w-auto [&>label]:flex-auto"
          />
        ) : (
          <span className="ps-3 text-ui-12 font-medium text-muted-foreground">
            {files.length === 1
              ? t("chatExtras.edits.filesOne")
              : t("chatExtras.edits.files", { count: files.length })}
          </span>
        )}
        <span className="min-w-0 flex-1" />
        {files.length > 1 ? (
          <>
            <RowAction
              icon={anyOpen ? ContractArrowsIcon : ExpandArrowsIcon}
              label={t(
                anyOpen
                  ? "chatExtras.edits.collapseAll"
                  : "chatExtras.edits.expandAll",
              )}
              onClick={() =>
                setToggled(
                  Object.fromEntries(
                    files.map((file) => [file.path, !anyOpen]),
                  ),
                )
              }
            />
            <Counts added={added} removed={removed} className="pe-2" />
          </>
        ) : null}
      </div>
      <ul className="flex min-h-0 flex-1 flex-col overflow-y-auto px-3 py-2">
        {files.map((file) => (
          <FileRow
            key={file.path}
            file={file}
            open={isOpen(file.path)}
            onToggle={() =>
              setToggled({ ...toggled, [file.path]: !isOpen(file.path) })
            }
            onOpen={() => onOpen(file)}
            onShow={() => onShow(file)}
          />
        ))}
      </ul>
    </div>
  );
}
