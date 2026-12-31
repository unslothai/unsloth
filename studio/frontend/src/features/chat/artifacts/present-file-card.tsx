// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

// The present_file handover card: the artifact-card chrome shared with the render_html canvas
// card, widened to every file type. Renders from the persisted tool result, so a reloaded chat
// shows the same cards.

import {
  Download01Icon,
  InternetIcon,
  LinkSquare02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { memo, useCallback, useState } from "react";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { embedSandboxImages } from "@/components/assistant-ui/sandbox-html-images";
import {
  type SandboxFile,
  sandboxFileOpenKey,
} from "@/components/assistant-ui/sandbox-files";
import {
  ATTACHMENT_KIND_ICON_CLASS,
  ATTACHMENT_KIND_ICONS,
  attachmentFileKind,
  attachmentKindSubtitle,
} from "../lib/attachment-file-kind";
import { loadSandboxFile, noteLaterVersion } from "@/components/assistant-ui/link-context-menu";
import {
  DOWNLOAD_ALL_MAX_BYTES,
  exceedsDownloadAllLimit,
  presentFileZipName,
} from "@/components/assistant-ui/present-file-zip-name";
import { saveSandboxFile } from "@/components/assistant-ui/sandbox-download";
import { authFetch } from "@/features/auth";
import {
  filesOpenInBrowser,
  openFileInBrowser,
  openHtmlInBrowser,
  useBrowserPanelAvailable,
  useBrowserStore,
} from "@/features/browser";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import {
  downloadBlobStreaming,
  isDownloadCancelled,
} from "@/lib/native-files";
import { zipBlobs } from "@/lib/zip-blobs";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";

import {
  ARTIFACT_CARD_HOVER_CLASS,
  ARTIFACT_CARD_ICON_DISC_CLASS,
  ARTIFACT_CARD_MENU_CLASS,
  ARTIFACT_CARD_OVERLAY_CLASS,
  ARTIFACT_CARD_SPLIT_CLASS,
  ARTIFACT_CARD_SPLIT_PRIMARY_CLASS,
  ARTIFACT_CARD_SPLIT_TRIGGER_CLASS,
  ARTIFACT_CARD_SUBTITLE_CLASS,
  ARTIFACT_CARD_SURFACE_CLASS,
  ARTIFACT_CARD_TEXT_CLASS,
  ARTIFACT_CARD_TITLE_CLASS,
  MenuGlyph,
} from "./artifact-card-chrome";
import { PageOpenError, openInDefaultBrowser } from "./default-browser-page";

// Mirrors _ARTIFACT_PAGE_MAX_BYTES in the backend, which answers 413 above this; the guard spares
// reading a huge file into a string and POSTing it only to be refused.
const DEFAULT_BROWSER_HTML_MAX_BYTES = 8 * 1024 * 1024;
// The server checks its limit after adding its prelude; base64 is 4/3 of the image bytes.
const EMBEDDED_IMAGE_ROOM_BYTES = 64 * 1024;

function basename(name: string): string {
  return name.slice(name.lastIndexOf("/") + 1);
}

function folderOf(name: string): string | null {
  const cut = name.lastIndexOf("/");
  return cut === -1 ? null : name.slice(0, cut);
}

function PresentFileCard({ sessionId, file }: { sessionId: string; file: SandboxFile }) {
  const panelAvailable = useBrowserPanelAvailable();
  const [busy, setBusy] = useState(false);
  const [missing, setMissing] = useState(false);

  // The persisted-result validator only guarantees `name`; an imported backup can carry a
  // non-string title, and one bad optional field must not take the whole handover down.
  const title = (typeof file.title === "string" ? file.title.trim() : "") || basename(file.name);
  const folder = folderOf(file.name);
  // One classification (the tabs') feeds glyph, colour and label, so card and tab never disagree.
  const kind = attachmentFileKind(file.name, undefined);
  const kindLabel = attachmentKindSubtitle(file.name);
  const subtitle = missing ? "No longer available" : [kindLabel, folder].filter(Boolean).join(" · ");

  const save = useCallback(async () => {
    setBusy(true);
    try {
      await saveSandboxFile(sessionId, file.name);
      setMissing(false);
    } catch (error) {
      // saveSandboxFile refuses a gone file with "Download refused (404)"; the card should say so.
      if (error instanceof Error && /refused \((404|410)\)/.test(error.message)) setMissing(true);
      if (!isDownloadCancelled(error)) toast.error(`Could not save ${title}.`);
    } finally {
      setBusy(false);
    }
  }, [file.name, sessionId, title]);

  const openInPanel = useCallback(async () => {
    setBusy(true);
    // The fetch outlives the click: if the user switches chats before it resolves, the panel's
    // openTab would claim the tab for whichever chat is then on screen. Capture the initiating
    // chat and bail if it is no longer showing, like the removed HTML opener's stillWanted guard.
    const chatAtClick = useBrowserStore.getState().chat;
    try {
      const blob = await loadSandboxFile(sessionId, file.name);
      if (useBrowserStore.getState().chat !== chatAtClick) return;
      const shortName = basename(file.name);
      // The shared classification decides the HTML path, so the panel opens what the tab would.
      if (kind === "web") {
        const code = await blob.text();
        if (useBrowserStore.getState().chat !== chatAtClick) return;
        openHtmlInBrowser({
          sandbox: { sessionId, file: file.name },
          key: sandboxFileOpenKey(sessionId, file.name),
          name: shortName,
          code,
        });
      } else {
        const contentType =
          blob.type && blob.type !== "application/octet-stream" ? blob.type : undefined;
        openFileInBrowser({
          blob,
          name: shortName,
          contentType,
          key: sandboxFileOpenKey(sessionId, file.name),
        });
      }
      setMissing(false);
    } catch (error) {
      // loadSandboxFile rejects with "HTTP <status>"; only a gone file reads as missing, a
      // transport failure must not tell the user the file no longer exists.
      if (error instanceof Error && /^HTTP (404|410)$/.test(error.message)) setMissing(true);
      toast.error(`Could not open ${title}.`);
    } finally {
      setBusy(false);
    }
  }, [file.name, kind, sessionId, title]);

  // Mirrors the canvas card's Default browser: HTML renders through the sandboxed artifact-preview
  // page, never a URL pointed at the sandbox route, which would run model-written HTML in
  // Studio's origin. Everything else downloads, which is what the route serves anyway.
  const openDefault = useCallback(() => {
    if (kind !== "web") {
      void save();
      return;
    }
    // The thunk form matters: openInDefaultBrowser opens the tab synchronously inside the click,
    // before awaiting the thunk, so the popup blocker allows it. A pre-awaited string would not.
    setBusy(true);
    void openInDefaultBrowser(async () => {
      try {
        const blob = await loadSandboxFile(sessionId, file.name);
        if (blob.size > DEFAULT_BROWSER_HTML_MAX_BYTES) {
          throw new PageOpenError("This page is too large for your browser. Download it instead.");
        }
        const text = await blob.text();
        // The external page has no base URL into the sandbox, so relative images must be embedded.
        // Images past the limit must not stop a page that fits on its own from opening.
        const limit = DEFAULT_BROWSER_HTML_MAX_BYTES - EMBEDDED_IMAGE_ROOM_BYTES;
        const room = Math.floor(((limit - new Blob([text]).size) * 3) / 4);
        const html = await embedSandboxImages(text, { sessionId, file: file.name }, authFetch, {
          maxBytes: room,
          deadlineMs: 10_000,
          onLaterVersion: noteLaterVersion,
        }).catch(() => text);
        return new Blob([html]).size <= limit ? html : text;
      } catch (error) {
        if (error instanceof Error && /^HTTP (404|410)$/.test(error.message)) setMissing(true);
        throw error;
      }
    }).finally(() => setBusy(false));
  }, [kind, save, sessionId, file.name]);

  // filesOpenInBrowser honours the user's "open files in the panel" preference, not just panel presence.
  const open = () => (filesOpenInBrowser() ? void openInPanel() : openDefault());

  return (
    <div className="w-full max-w-xl" aria-busy={busy}>
      <div className={cn(ARTIFACT_CARD_SURFACE_CLASS, !busy && ARTIFACT_CARD_HOVER_CLASS)}>
        <button
          type="button"
          disabled={busy}
          onClick={open}
          aria-label={`Open ${title}`}
          title={file.name}
          className={ARTIFACT_CARD_OVERLAY_CLASS}
        />
        <span aria-hidden={true} className={ARTIFACT_CARD_ICON_DISC_CLASS}>
          <HugeiconsIcon
            icon={ATTACHMENT_KIND_ICONS[kind]}
            strokeWidth={1.75}
            className={cn("size-6", ATTACHMENT_KIND_ICON_CLASS[kind])}
          />
        </span>
        <span className={ARTIFACT_CARD_TEXT_CLASS}>
          <span className={ARTIFACT_CARD_TITLE_CLASS} dir="auto" translate="no">
            {title}
          </span>
          <span className={ARTIFACT_CARD_SUBTITLE_CLASS}>
            {busy ? <span className="shimmer motion-reduce:animate-none">Opening…</span> : subtitle}
          </span>
        </span>
        <div className={cn(ARTIFACT_CARD_SPLIT_CLASS, busy && "opacity-50")}>
          <button
            type="button"
            disabled={busy}
            onClick={open}
            className={ARTIFACT_CARD_SPLIT_PRIMARY_CLASS}
          >
            Open in
          </button>
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <button
                type="button"
                disabled={busy}
                aria-label="More ways to open"
                className={ARTIFACT_CARD_SPLIT_TRIGGER_CLASS}
              >
                <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={1.75} className="size-4" />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" sideOffset={8} className={ARTIFACT_CARD_MENU_CLASS}>
              {panelAvailable ? (
                <DropdownMenuItem onSelect={() => void openInPanel()}>
                  <MenuGlyph icon={InternetIcon} />
                  Unsloth Browser
                </DropdownMenuItem>
              ) : null}
              {/* For non-HTML the default-browser action is a download, identical to the item below. */}
              {kind === "web" ? (
                <DropdownMenuItem onSelect={openDefault}>
                  <MenuGlyph icon={LinkSquare02Icon} />
                  Default browser
                </DropdownMenuItem>
              ) : null}
              <DropdownMenuSeparator />
              <DropdownMenuItem onSelect={() => void save()}>
                <MenuGlyph icon={Download01Icon} />
                Download
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>
    </div>
  );
}

/** One card per handed-over file, plus a "Download all" when there is more than one. */
export const PresentFileCards = memo(function PresentFileCards({
  sessionId,
  files,
  zipName,
}: {
  sessionId: string;
  files: readonly SandboxFile[];
  /** The model's choice for the archive name; sanitized here, with a safe fallback. */
  zipName?: string;
}) {
  const [downloadingAll, setDownloadingAll] = useState(false);

  // One zip instead of N browser downloads. Eager loading skips a gone file with a count instead of
  // failing the whole archive; exceedsDownloadAllLimit keeps the memory bounded.
  const downloadAll = async () => {
    // The pre-check uses the persisted sizes, which go stale when a file was overwritten after the
    // handover; the loop below enforces the same limit against the bytes actually fetched.
    if (exceedsDownloadAllLimit(files)) {
      toast.error("These files are too large to zip together. Download them individually.");
      return;
    }
    setDownloadingAll(true);
    const entries: { name: string; blob: Blob }[] = [];
    let failed = 0;
    let fetchedBytes = 0;
    for (const file of files) {
      try {
        const blob = await loadSandboxFile(sessionId, file.name);
        fetchedBytes += blob.size;
        if (fetchedBytes > DOWNLOAD_ALL_MAX_BYTES) {
          setDownloadingAll(false);
          toast.error("These files are too large to zip together. Download them individually.");
          return;
        }
        entries.push({ name: file.name, blob });
      } catch (error) {
        if (!isDownloadCancelled(error)) failed += 1;
      }
    }
    // Only non-cancelled failures early-return; an all-cancelled load is not an error.
    if (entries.length === 0 && failed > 0) {
      setDownloadingAll(false);
      toast.error("Could not read the presented files.");
      return;
    }
    if (entries.length > 0) {
      try {
        await downloadBlobStreaming(await zipBlobs(entries), presentFileZipName(zipName));
      } catch (error) {
        if (!isDownloadCancelled(error)) toast.error("Could not save the files as a zip.");
      }
    }
    setDownloadingAll(false);
    if (failed > 0) toast.error(`Could not read ${failed} of ${files.length} files.`);
  };

  if (files.length === 0) return null;
  return (
    <div className="mt-2 flex flex-col gap-2">
      {files.map((file) => (
        <PresentFileCard key={file.name} sessionId={sessionId} file={file} />
      ))}
      {files.length > 1 ? (
        <button
          type="button"
          onClick={() => void downloadAll()}
          disabled={downloadingAll}
          className="btn-fill flex w-fit items-center gap-2 rounded-full px-3 py-1.5 text-xs text-foreground disabled:opacity-60"
        >
          <HugeiconsIcon icon={Download01Icon} className="size-3.5 shrink-0" />
          {downloadingAll ? "Preparing…" : `Download all (${files.length})`}
        </button>
      ) : null}
    </div>
  );
});
