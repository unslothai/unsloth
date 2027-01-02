// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { useTraceExpanded } from "@/components/assistant-ui/trace-expanded";
import { CodeIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { Spinner } from "@/components/ui/spinner";

import { SandboxFiles } from "./sandbox-files-view";
import {
  folderSession,
  isSandboxFileList,
  isTablePreview,
  pythonOutputForCopy,
  type SandboxFile,
  type TablePreview,
} from "./sandbox-files";
import {
  BACKGROUND_TAIL_LINES,
  backgroundLookupSummary,
  backgroundTaskLabel,
  preferSanitizedFullToolOutput,
  useBackgroundTask,
  toolResultText,
  useChatPreferencesStore,
  useToolAwaitingApproval,
  useToolOutput,
} from "@/features/chat";
import { openImageViewer } from "@/components/image-viewer";
import { useT } from "@/i18n";
import { urlToBlob } from "@/lib/native-files";
import { cn } from "@/lib/utils";
import type { ToolCallMessagePartComponent } from "@assistant-ui/react";
import { useAuiState, useToolArgsStatus } from "@assistant-ui/react";
import { type RefObject, memo, useEffect, useMemo, useRef, useState } from "react";
import { loadSandboxFile } from "./link-context-menu";
import { pythonToolImagePath } from "./python-tool-image-path";
import { temporaryChatOf } from "./session-images";
import {
  MAX_PICTURES_BELOW_CARD,
  type PictureCopy,
  picturesBelowCard,
  viewedCopy,
} from "./tool-pictures";
import { useMessageMemo } from "./use-message-memo";
import { useSandboxImage } from "./use-sandbox-image";
import { useSideSession } from "./use-side-session";
import { CopyBtn, ToolCodeCell } from "./tool-code-cell";
import { isToolCallRunning, toolArgText } from "./tool-arg-text";
import {
  ToolFallbackContent,
  ToolFallbackRoot,
  ToolFallbackTrigger,
} from "./tool-fallback";
import { ToolLiveOutput } from "./tool-live-output";
import { ToolResultOutput } from "./tool-result-output";
import { ToolTable } from "./tool-table";
import { VersionNote } from "./version-note";
import { BackgroundTaskPanel } from "./background-task-panel";

interface StructuredResult {
  text: string;
  images: string[];
  sessionId: string;
  files?: SandboxFile[];
  table?: unknown;
}


function CodeGlyph(props: { className?: string }) {
  return <HugeiconsIcon icon={CodeIcon} {...props} />;
}
function isStructuredResult(val: unknown): val is StructuredResult {
  if (typeof val !== "object" || val === null) return false;
  const v = val as { files?: unknown };
  return (
    "text" in val &&
    "images" in val &&
    "sessionId" in val &&
    // Persisted content can carry anything, and the card reads each entry's name.
    isSandboxFileList(v.files)
  );
}

type RecordedPicture = { size?: number | null; copy?: PictureCopy };

function keptCopy(file: Blob | null, { size, copy }: RecordedPicture): string | undefined {
  const same = file !== null && (size == null || file.size === size);
  return same || !copy ? undefined : `data:${copy.mimeType};base64,${copy.data}`;
}

function PythonToolImage({
  sessionId,
  filename,
  recorded,
  loaded,
  onOpen,
}: {
  sessionId: string;
  filename: string;
  recorded: RecordedPicture;
  loaded: RefObject<Map<string, Blob | string>>;
  onOpen: () => void;
}) {
  const t = useT();
  const path = pythonToolImagePath(sessionId, filename);
  const { ref, state } = useSandboxImage(path);
  const blob = state.status === "loaded" ? state.blob : null;
  const kept = state.status === "idle" ? undefined : keptCopy(blob, recorded);
  const onPage = kept ?? blob;

  useEffect(() => {
    if (!onPage) return;
    const pictures = loaded.current;
    pictures.set(filename, onPage);
    return () => {
      pictures.delete(filename);
    };
  }, [loaded, filename, onPage]);

  if (state.status === "failed" && !kept) return null;

  return (
    <button
      type="button"
      aria-label={t("library.viewer.openImageNamed", { prompt: filename })}
      onClick={onOpen}
      className="max-w-full cursor-zoom-in rounded-lg focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      <img
        ref={ref}
        data-chat-sandbox-path={path}
        src={kept ?? (state.status === "loaded" ? state.url : undefined)}
        alt={filename}
        loading="lazy"
        className="block h-auto max-h-[min(70dvh,620px)] max-w-full rounded-lg border border-border"
      />
      {kept ? null : <VersionNote state={state} url={path} />}
    </button>
  );
}

export function ToolPictures({
  sessionId,
  images,
  files,
  copies,
  className,
}: {
  sessionId: string;
  images: readonly string[];
  files?: readonly SandboxFile[];
  copies?: readonly (PictureCopy | undefined)[];
  className?: string;
}) {
  const loaded = useRef(new Map<string, Blob | string>());
  const root = useRef<HTMLDivElement>(null);
  if (!sessionId || images.length === 0) return null;
  const recorded = (index: number): RecordedPicture => ({
    size: files?.find((file) => file.name === images[index])?.size,
    copy: copies?.[index],
  });
  const loadUnseen = async (index: number) => {
    const file = await loadSandboxFile(sessionId, images[index]).catch((error: unknown) => {
      if (copies?.[index]) return null;
      throw error;
    });
    return keptCopy(file, recorded(index)) ?? file!;
  };
  const open = (start: number) =>
    openImageViewer(
      images.map((name, index) => {
        // A later run can overwrite the file, so open the picture shown on the page.
        const shown = loaded.current.get(name);
        return {
          key: `${sessionId}/${name}`,
          temporaryChat: temporaryChatOf(root.current),
          title: name,
          fileName: name.slice(name.lastIndexOf("/") + 1),
          load: async () => {
            const picture = shown ?? (await loadUnseen(index));
            return typeof picture === "string" ? urlToBlob(picture) : picture;
          },
        };
      }),
      start,
    );
  return (
    <div ref={root} className={cn("mt-2 flex flex-col items-start gap-2", className)}>
      {images.map((filename, index) => (
        <PythonToolImage
          key={filename}
          sessionId={sessionId}
          filename={filename}
          recorded={recorded(index)}
          loaded={loaded}
          onOpen={() => open(index)}
        />
      ))}
    </div>
  );
}

const sameItems = <T,>(a: readonly T[], b: readonly T[]) =>
  a.length === b.length && a.every((item, index) => item === b[index]);

export function PicturesBelowCard({
  toolCallId,
  sessionId,
  images,
  files,
}: {
  toolCallId: string;
  sessionId: string;
  images: readonly string[];
  files: readonly SandboxFile[];
}) {
  const names = useMessageMemo(
    (message) => picturesBelowCard(message.parts, toolCallId, images),
    [toolCallId, images],
    sameItems,
  );
  const copies = useMessageMemo(
    (message) => names.map((name) => viewedCopy(message.parts, toolCallId, name)),
    [toolCallId, names],
    sameItems,
  );
  return (
    <ToolPictures
      className="ml-5"
      sessionId={sessionId}
      images={names}
      files={files}
      copies={copies}
    />
  );
}

const PythonToolUIImpl: ToolCallMessagePartComponent = ({
  toolCallId,
  args,
  result,
  status,
}) => {
  const code = toolArgText((args as { code?: unknown })?.code);
  const firstLine = code.split("\n")[0]?.slice(0, 60) ?? "";
  const isRunning = isToolCallRunning(status);
  // Streaming args mean the model is still writing the code, not running it.
  const { propStatus } = useToolArgsStatus();
  const isWritingCode = isRunning && propStatus.code === "streaming";

  let output: string;
  let images: string[] = [];
  let files: SandboxFile[] = [];
  let ranIn = "";
  let table: TablePreview | undefined;

  if (isStructuredResult(result)) {
    output = result.text;
    images = result.images;
    files = result.files ?? [];
    ranIn = folderSession(result);
    if (isTablePreview(result.table)) table = result.table;
  } else if (result != null) {
    output = toolResultText(result);
  } else {
    output = "";
  }
  const sessionId = useSideSession(ranIn);

  const [asText, setAsText] = useState(false);
  const fullOutput = useToolOutput("toolFullOutput", toolCallId);
  const displayOutput = useMemo(
    () => preferSanitizedFullToolOutput(fullOutput, output),
    [fullOutput, output],
  );

  // The gate opens only once the call parsed, so pending approval means the script is written.
  const awaitingApproval = useToolAwaitingApproval(toolCallId);
  const isWriting = isWritingCode && !awaitingApproval;
  const taskLabel = isRunning ? null : backgroundTaskLabel(output);
  const threadId = useAuiState(({ threadListItem }) => threadListItem.remoteId);
  const background = useBackgroundTask(threadId, taskLabel, BACKGROUND_TAIL_LINES);
  const traceExpanded = useTraceExpanded();
  const collapseByDefault = useChatPreferencesStore(
    (state) => !traceExpanded && state.toolVisibility === "collapsed",
  );
  const scriptCell = code ? (
    <div className="mt-1 pl-5">
      <ToolCodeCell
        label="script"
        code={code}
        language="python"
        downloadName="script.py"
        streaming={isWriting}
      />
    </div>
  ) : null;

  return (
    // Script is outside ToolFallbackContent: shown on reopen unless tool calls are collapsed; approval shows it.
    <ToolFallbackRoot
      data-chat-tool-call={toolCallId}
      defaultOpen={isRunning}
      awaitingApproval={awaitingApproval}
    >
      <ToolFallbackTrigger
        toolName={firstLine ? `Python: ${firstLine}` : "Python"}
        status={status}
        icon={CodeGlyph}
        suffix={taskLabel ? backgroundLookupSummary(background.lookup) : undefined}
      />
      {!collapseByDefault && scriptCell}
      <ToolFallbackContent>
        {collapseByDefault && scriptCell}
        <div className="border-l-2 border-muted-foreground/20 pl-2">
          {isRunning ? (
            <>
              <div className="mt-2 flex items-center gap-2 text-sm text-muted-foreground">
                <Spinner className="size-3.5" />
                <span>
                  {awaitingApproval
                    ? "Waiting for approval…"
                    : isWriting
                      ? "Writing code…"
                      : "Running…"}
                </span>
              </div>
              <ToolLiveOutput toolCallId={toolCallId} />
            </>
          ) : taskLabel ? (
            <div className="border-t border-dashed">
              <BackgroundTaskPanel
                lookup={background.lookup}
                refresh={background.refresh}
                resultText={output}
              />
            </div>
          ) : displayOutput ? (
            <div className="mt-2 border-t border-dashed pt-2">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-muted-foreground">
                  output
                </span>
                <CopyBtn text={pythonOutputForCopy(displayOutput, table, asText)} />
              </div>
              {table && !asText ? (
                <ToolTable table={table} onShowText={() => setAsText(true)} />
              ) : (
                <ToolResultOutput text={displayOutput} />
              )}
            </div>
          ) : null}

          {images.length > MAX_PICTURES_BELOW_CARD && (
            <ToolPictures sessionId={sessionId} images={images} />
          )}
        </div>
      </ToolFallbackContent>
      <PicturesBelowCard
        toolCallId={toolCallId}
        sessionId={sessionId}
        images={images}
        files={files}
      />
      <SandboxFiles className="ml-5" sessionId={sessionId} files={files} />
    </ToolFallbackRoot>
  );
};

export const PythonToolUI = memo(
  PythonToolUIImpl,
) as unknown as ToolCallMessagePartComponent;
PythonToolUI.displayName = "PythonToolUI";
