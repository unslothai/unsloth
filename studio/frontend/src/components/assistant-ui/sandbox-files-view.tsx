// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Download01Icon,
  FileEmpty02Icon,
} from "@hugeicons/core-free-icons";
import { FolderOpenIcon } from "@/lib/folder-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useState } from "react";
import { toast } from "sonner";

import { filesOpenInBrowser, openFileInBrowser, openHtmlInBrowser } from "@/features/browser";
import { SandboxHtmlPreviews } from "@/features/chat";
import { formatBytes } from "@/features/hub";
import { useT } from "@/i18n";
import { isTauri } from "@/lib/api-base";
import { isDownloadCancelled } from "@/lib/native-files";
import { cn } from "@/lib/utils";

import { FileContextMenu } from "./link-context-menu";
import { loadSandboxFile } from "./sandbox-file-load";
import { saveSandboxFile } from "./sandbox-download";
import { type SandboxFile, sandboxFilePath } from "./sandbox-files";
import { revealSandbox } from "./sandbox-reveal";

function SandboxFileRow({
  sessionId,
  file,
}: {
  sessionId: string;
  file: SandboxFile;
}) {
  const [busy, setBusy] = useState(false);

  const save = useCallback(async () => {
    setBusy(true);
    try {
      await saveSandboxFile(sessionId, file.name);
    } catch (error) {
      if (!isDownloadCancelled(error)) {
        toast.error(`Could not save ${file.name}.`);
      }
    } finally {
      setBusy(false);
    }
  }, [file.name, sessionId]);

  const open = useCallback(async () => {
    if (!filesOpenInBrowser()) {
      await save();
      return;
    }
    try {
      const blob = await loadSandboxFile(sessionId, file.name);
      const shortName = file.name.slice(file.name.lastIndexOf("/") + 1);
      const refetch = () => loadSandboxFile(sessionId, file.name);
      if (/\.html?$/i.test(file.name)) {
        openHtmlInBrowser({
          sandbox: { sessionId, file: file.name },
          key: `sandbox:${sessionId}:${file.name}`,
          name: shortName,
          code: blob,
          refetch,
        });
        return;
      }
      const contentType = blob.type && blob.type !== "application/octet-stream" ? blob.type : undefined;
      openFileInBrowser({
        blob,
        name: shortName,
        contentType,
        key: `sandbox:${sessionId}:${file.name}`,
        sandbox: { sessionId, file: file.name },
        refetch,
      });
    } catch {
      toast.error(`Could not open ${file.name}.`);
    }
  }, [file.name, save, sessionId]);

  return (
    <FileContextMenu
      file={{
        name: file.name.slice(file.name.lastIndexOf("/") + 1),
        load: () => loadSandboxFile(sessionId, file.name),
        open: () => void open(),
        sandbox: { sessionId, file: file.name },
      }}
    >
      <span
        data-chat-sandbox-path={sandboxFilePath(sessionId, file.name)}
        className="btn-fill flex items-center rounded-full text-xs text-foreground"
      >
        <button
          type="button"
          onClick={() => void open()}
          title={`Open ${file.name}`}
          className="flex min-w-0 items-center gap-2 rounded-full py-1 pl-2 pr-1"
        >
          <HugeiconsIcon icon={FileEmpty02Icon} className="size-3.5 shrink-0" />
          <span className="truncate font-mono">{file.name}</span>
          {file.size != null && (
            <span className="text-muted-foreground">{formatBytes(file.size)}</span>
          )}
        </button>
        <button
          type="button"
          onClick={() => void save()}
          disabled={busy}
          title={`Save ${file.name}`}
          aria-label={`Save ${file.name}`}
          className="grid place-items-center rounded-full py-1 pl-1 pr-2 text-muted-foreground hover:text-foreground disabled:opacity-60"
        >
          <HugeiconsIcon icon={Download01Icon} className="size-3.5 shrink-0" />
        </button>
      </span>
    </FileContextMenu>
  );
}

/** Opens the folder on desktop only: the backend opens the file manager. */
function SandboxFolderLabel({
  sessionId,
  label,
}: {
  sessionId: string;
  label: string;
}) {
  const open = useCallback(() => {
    revealSandbox(sessionId).catch(() => {
      toast.error("Could not open the chat folder.");
    });
  }, [sessionId]);

  if (!isTauri) {
    return (
      <span
        className="text-xs font-medium text-muted-foreground"
        title="Opening the folder needs the desktop app. In a browser, save a file with the button below."
      >
        {label}
      </span>
    );
  }
  return (
    <button
      type="button"
      onClick={open}
      title="Open the folder these files were written to"
      className="flex items-center gap-1 text-xs font-medium text-muted-foreground hover:text-foreground"
    >
      <HugeiconsIcon icon={FolderOpenIcon} className="size-3.5 shrink-0" />
      {label}
    </button>
  );
}

export function SandboxFiles({
  sessionId,
  files,
  edited = false,
  className,
}: {
  sessionId: string;
  files: SandboxFile[];
  edited?: boolean;
  className?: string;
}) {
  const t = useT();
  if (!sessionId || files.length === 0) return null;
  return (
    // No divider: the row is outside the collapsible, so collapsed cards keep no stray rule.
    <div className={cn("mt-2", className)}>
      <SandboxFolderLabel
        sessionId={sessionId}
        label={edited ? t("chatFiles.edited") : files.length === 1 ? "file changed" : "files changed"}
      />
      <div className="mt-1 flex flex-wrap gap-1.5">
        {files.map((file) => (
          <SandboxFileRow key={file.name} sessionId={sessionId} file={file} />
        ))}
      </div>
      <SandboxHtmlPreviews sessionId={sessionId} files={files} />
    </div>
  );
}
