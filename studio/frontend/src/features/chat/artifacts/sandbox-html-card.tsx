// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import { authFetch } from "@/features/auth";
import { embedSandboxImages } from "@/components/assistant-ui/sandbox-html-images";
import { loadSandboxFile, noteLaterVersion } from "@/components/assistant-ui/link-context-menu";
import { saveSandboxFile } from "@/components/assistant-ui/sandbox-download";
import type { SandboxFile } from "@/components/assistant-ui/sandbox-files";
import {
  type HtmlView,
  type SandboxHtmlTextResult,
  type StillWanted,
  autoOpenClaimKey,
  createSandboxHtmlOpener,
  sandboxHtmlAutoOpens,
} from "@/components/assistant-ui/sandbox-html-open";
import {
  AUTO_OPEN_MAX_BYTES,
  EXTERNAL_PAGE_MAX_BYTES,
  MAX_HTML_PREVIEW_CARDS,
  type SandboxHtmlAutoOpen,
  previewableHtmlFiles,
  sandboxHtmlAutoOpen,
  sandboxHtmlLabels,
  sandboxHtmlOpenKey,
} from "@/components/assistant-ui/sandbox-html-preview";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  openHtmlInBrowser,
  useBrowserPanelAvailable,
  useBrowserPrefsStore,
  useBrowserStore,
  useShownHtmlView,
} from "@/features/browser";
import { appSessionStartedAt } from "@/lib/app-session-start";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { copyToClipboardFrom } from "@/lib/copy-to-clipboard";
import { isDownloadCancelled } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import {
  CodeXmlIcon,
  Download01Icon,
  InternetIcon,
  LinkSquare02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { liveMarkOf } from "../live/live-replies";
import { showsPage } from "../live/python-page";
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

// Same tab as the file chip above the card.
const opener = createSandboxHtmlOpener({ load: loadSandboxFile, openPage: openHtmlInBrowser });

let lastAutoOpen: Promise<unknown> = Promise.resolve();

type Failure = Extract<SandboxHtmlTextResult, { ok: false }>["reason"];

function whileThisChatShows(): StillWanted {
  const chat = useBrowserStore.getState().chat;
  return () => useBrowserStore.getState().chat === chat;
}

function failureMessage(reason: Failure, name: string, panelAvailable: boolean): string {
  if (reason === "missing") return `${name} is no longer available.`;
  if (reason === "too-large") {
    return panelAvailable
      ? "This page is too large for your browser. Open it in the Unsloth Browser instead."
      : "This page is too large for your browser. Download it instead.";
  }
  return `Couldn't open ${name}.`;
}

function SandboxHtmlCard({
  sessionId,
  file,
  autoOpen,
  autoOpenClaim,
}: {
  sessionId: string;
  file: string;
  autoOpen: SandboxHtmlAutoOpen;
  autoOpenClaim: string;
}) {
  const { title, folder } = useMemo(() => sandboxHtmlLabels(file), [file]);
  const panelAvailable = useBrowserPanelAvailable();
  const shownView = useShownHtmlView(sandboxHtmlOpenKey(sessionId, file));
  const [busy, setBusy] = useState(false);
  const [missing, setMissing] = useState(false);
  // The fetch outlives a card scrolled out of the message window.
  const mountedRef = useRef(true);
  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const settle = useCallback(
    (reason: Failure | null, quiet = false) => {
      if (mountedRef.current) {
        setBusy(false);
        setMissing(reason === "missing");
      }
      if (reason && !quiet) toast.error(failureMessage(reason, title, panelAvailable));
    },
    [panelAvailable, title],
  );

  const openInPanel = useCallback(
    async (view: HtmlView) => {
      setBusy(true);
      const result = await opener.open({ sessionId, file, view, stillWanted: whileThisChatShows() });
      settle(result.ok ? null : result.reason);
    },
    [file, sessionId, settle],
  );

  const openDefault = () => {
    setBusy(true);
    let failure: Failure | null = null;
    // Synchronous in the click so the popup blocker allows the tab.
    void openInDefaultBrowser(async () => {
      const result = await opener.readText({ sessionId, file, maxBytes: EXTERNAL_PAGE_MAX_BYTES });
      if (result.ok) {
        // The server checks its limit after adding its prelude; base64 is 4/3 of the image bytes.
        const limit = EXTERNAL_PAGE_MAX_BYTES - 64 * 1024;
        const room = Math.floor(((limit - new Blob([result.text]).size) * 3) / 4);
        const html = await embedSandboxImages(result.text, { sessionId, file }, authFetch, { maxBytes: room, deadlineMs: 10_000, onLaterVersion: noteLaterVersion }).catch(() => result.text);
        // Images past the limit must not stop a page that fits on its own from opening.
        return new Blob([html]).size <= limit ? html : result.text;
      }
      failure = result.reason;
      throw new PageOpenError(failureMessage(failure, title, panelAvailable));
    }).finally(() => settle(failure, true));
  };

  const open = (view: HtmlView) => (panelAvailable ? void openInPanel(view) : openDefault());
  const toggle = () => {
    if (panelAvailable && shownView === "preview") {
      useBrowserStore.getState().closePanel();
      return;
    }
    open("preview");
  };

  const copy = () =>
    void copyToClipboardFrom(async () => {
      const result = await opener.readText({ sessionId, file });
      if (mountedRef.current) setMissing(!result.ok && result.reason === "missing");
      if (result.ok) return result.text;
      throw new Error(result.reason);
    }).then((ok) => (ok ? toast.success("HTML copied") : toast.error("Couldn't copy the HTML.")));

  const download = () =>
    void saveSandboxFile(sessionId, file).then(
      () => {
        if (mountedRef.current) setMissing(false);
      },
      (error) => {
        if (!isDownloadCancelled(error)) toast.error(`Could not save ${title}.`);
      },
    );

  // Once per page: the registry outlives this mount.
  const autoOpenAttemptedRef = useRef(false);
  useEffect(() => {
    if (autoOpen === "never" || autoOpen === "wait" || autoOpenAttemptedRef.current) return;
    autoOpenAttemptedRef.current = true;
    // A declined page takes its claim too, so turning the preference on later opens nothing old.
    if (!sandboxHtmlAutoOpens.claim(autoOpenClaim) || autoOpen === "declined") return;
    lastAutoOpen = opener
      .open({
        sessionId,
        file,
        view: "preview",
        stillWanted: whileThisChatShows(),
        maxBytes: AUTO_OPEN_MAX_BYTES,
        after: lastAutoOpen,
      })
      .then((result) => settle(result.ok ? null : result.reason, true));
  }, [autoOpen, autoOpenClaim, file, sessionId, settle]);

  return (
    <div className="w-full max-w-xl" aria-busy={busy}>
      <div className={cn(ARTIFACT_CARD_SURFACE_CLASS, !busy && ARTIFACT_CARD_HOVER_CLASS)}>
        <button
          type="button"
          disabled={busy}
          onClick={toggle}
          aria-expanded={panelAvailable ? shownView === "preview" : undefined}
          aria-label={`Open ${file} preview`}
          title={file}
          className={ARTIFACT_CARD_OVERLAY_CLASS}
        />
        <span aria-hidden={true} className={ARTIFACT_CARD_ICON_DISC_CLASS}>
          <HugeiconsIcon icon={InternetIcon} strokeWidth={1.75} className="size-6 text-control-accent" />
        </span>
        <span className={ARTIFACT_CARD_TEXT_CLASS}>
          <span className={ARTIFACT_CARD_TITLE_CLASS} dir="auto" translate="no">
            {title}
          </span>
          <span className={ARTIFACT_CARD_SUBTITLE_CLASS}>
            {busy ? (
              <span className="shimmer motion-reduce:animate-none">Opening…</span>
            ) : missing ? (
              "No longer available"
            ) : folder ? (
              <>
                HTML preview · <span translate="no">{folder}</span>
              </>
            ) : (
              "HTML preview"
            )}
          </span>
        </span>
        <div className={cn(ARTIFACT_CARD_SPLIT_CLASS, busy && "opacity-50")}>
          <button
            type="button"
            disabled={busy}
            onClick={() => open("preview")}
            aria-pressed={panelAvailable ? shownView !== null : undefined}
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
                <DropdownMenuItem onSelect={() => void openInPanel("preview")}>
                  <MenuGlyph icon={InternetIcon} />
                  Unsloth Browser
                </DropdownMenuItem>
              ) : null}
              <DropdownMenuItem onSelect={openDefault}>
                <MenuGlyph icon={LinkSquare02Icon} />
                Default browser
              </DropdownMenuItem>
              {panelAvailable ? (
                <DropdownMenuItem onSelect={() => void openInPanel("source")}>
                  {/* </> draws small, so one size up. */}
                  <MenuGlyph icon={CodeXmlIcon} className="size-4.5" />
                  Code view
                </DropdownMenuItem>
              ) : null}
              <DropdownMenuSeparator />
              <DropdownMenuItem onSelect={copy}>
                <MenuGlyph icon={Copy01Icon} />
                Copy HTML
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={download}>
                <MenuGlyph icon={Download01Icon} />
                Download HTML
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>
    </div>
  );
}

function SandboxHtmlCards({ sessionId, files }: { sessionId: string; files: SandboxFile[] }) {
  const messageId = useAuiState(({ message }) => message.id);
  const toolCallId = useAuiState(({ part }) => (part.type === "tool-call" ? part.toolCallId : null));
  const messageCreatedAtMs = useAuiState(({ message }) =>
    message.createdAt instanceof Date ? message.createdAt.getTime() : null,
  );
  const [first] = files;
  const writing = useAuiState(
    ({ message }) => liveMarkOf(message.metadata) === "pages" && message.status?.type === "running",
  );
  const parts = useAuiState(({ message }) =>
    liveMarkOf(message.metadata) === "pages" && message.status?.type !== "running" ? message.parts : null,
  );
  const shown = useMemo(() => parts !== null && showsPage(parts, first.name), [parts, first.name]);
  const panelAvailable = useBrowserPanelAvailable();
  const openFilesInBrowser = useBrowserPrefsStore((state) => state.openFilesInBrowser);
  const autoOpen = sandboxHtmlAutoOpen({
    messageCreatedAtMs,
    appSessionStartedAtMs: appSessionStartedAt(),
    htmlFileCount: files.length,
    fileSizeBytes: first.size ?? null,
    liveReply: writing ? "writing" : shown ? "showsPage" : null,
    panelAvailable,
    openFilesInBrowser,
  });
  return (
    <div className="mt-2 flex flex-col gap-2">
      {files.slice(0, MAX_HTML_PREVIEW_CARDS).map((file) => (
        <SandboxHtmlCard
          key={file.name}
          sessionId={sessionId}
          file={file.name}
          autoOpen={autoOpen}
          autoOpenClaim={autoOpenClaimKey(messageId, toolCallId, sessionId, file.name)}
        />
      ))}
    </div>
  );
}

export function SandboxHtmlPreviews({
  sessionId,
  files,
}: {
  sessionId: string;
  files: readonly SandboxFile[];
}) {
  const htmlFiles = useMemo(() => previewableHtmlFiles(files), [files]);
  if (htmlFiles.length === 0) return null;
  return <SandboxHtmlCards sessionId={sessionId} files={htmlFiles} />;
}
