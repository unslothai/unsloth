// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import {
  type FileViewMode,
  openHtmlInBrowser,
  openReactInBrowser,
  useBrowserStore,
  useShownHtmlView,
} from "@/features/browser";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import {
  CodeXmlIcon,
  Download01Icon,
  InternetIcon,
  LinkSquare02Icon,
} from "@hugeicons/core-free-icons";
import { Copy01Icon } from "@/lib/copy-icon";
import { HugeiconsIcon } from "@hugeicons/react";
import { useEffect, useMemo, useRef } from "react";
import { useChatActive } from "../runtime-provider";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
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
import { type ReactFenceLang, reactComponentName } from "./html-fences";
import { needsNode, noteNodeAvailability, prepareReactPreview } from "./react-preview/react-preview";
import {
  hasAutoOpenedArtifact,
  rememberAutoOpenedArtifact,
  useChatArtifactsStore,
} from "./store";
import {
  type ChatArtifact,
  type ChatArtifactKind,
  type ChatArtifactSource,
  createChatArtifact,
  getArtifactFilename,
  htmlDocumentTitle,
} from "./types";

function openArtifactInBrowser(artifact: ChatArtifact, view: FileViewMode): void {
  openHtmlInBrowser({
    key: artifact.id,
    name: getArtifactFilename({ title: htmlDocumentTitle(artifact.code) ?? artifact.title }),
    code: artifact.code,
    view,
  });
}

/** The compiled page for a React component; the same page the Unsloth Browser runs. */
function reactPage(code: string, lang: ReactFenceLang, title: string): () => Promise<string> {
  return async () => {
    const prepared = await prepareReactPreview({ source: code, lang, title });
    noteNodeAvailability(prepared);
    if (prepared.status === "ready") return prepared.html;
    if (prepared.status === "compile-error") {
      throw new PageOpenError("This component didn't compile. Open it in the Unsloth Browser to see why.");
    }
    if (needsNode(prepared.reason)) {
      throw new PageOpenError("React previews need Node.js. Install it, then re-run Unsloth setup.");
    }
    throw new PageOpenError("Couldn't prepare this preview.");
  };
}

// The subtitle says "HTML preview", so untitled pages get a different title.
function displayFallbackTitle(title: string): string {
  const generic = /^HTML preview(?: (\d+))?$/.exec(title);
  if (!generic) return title;
  return generic[1] ? `Untitled page ${generic[1]}` : "Untitled page";
}

function displayReactFallbackTitle(title: string): string {
  const generic = /^React preview(?: (\d+))?$/.exec(title);
  if (!generic) return title;
  return generic[1] ? `Untitled component ${generic[1]}` : "Untitled component";
}

export function ArtifactCard({
  code,
  title,
  source,
  sourceToolCallId,
  sourceMessageId,
  className,
  autoOpen = false,
  isStreaming = false,
  kind = "html",
  lang = "tsx",
}: {
  code: string;
  title?: string | null;
  source: ChatArtifactSource;
  sourceToolCallId?: string | null;
  sourceMessageId?: string | null;
  className?: string;
  autoOpen?: boolean;
  isStreaming?: boolean;
  // A React card never opens on its own: opening it compiles and runs the component.
  kind?: ChatArtifactKind;
  lang?: ReactFenceLang;
}) {
  const activeThreadId = useChatRuntimeStore((state) => state.activeThreadId);
  const messageIdFromContext = useAuiState(({ message }) => message.id);
  const threadIdFromContext = useAuiState(
    ({ threads }) => threads.mainThreadId,
  );
  const artifactThreadId = threadIdFromContext ?? activeThreadId ?? null;
  const artifact = useMemo<ChatArtifact>(
    () =>
      createChatArtifact({
        code,
        title,
        source,
        sourceMessageId: sourceMessageId ?? messageIdFromContext ?? null,
        sourceToolCallId: sourceToolCallId ?? null,
        threadId: artifactThreadId,
        isStreaming,
      }),
    [
      artifactThreadId,
      code,
      isStreaming,
      messageIdFromContext,
      source,
      sourceMessageId,
      sourceToolCallId,
      title,
    ],
  );
  const isReact = kind === "react";
  const reactUnavailable = useChatArtifactsStore((state) => state.reactPreviewUnavailable);
  const shownView = useShownHtmlView(isReact ? `react:${artifact.id}` : artifact.id);
  // Only React cards: an HTML card's code is never scanned for a component name.
  const reactTitle = useMemo(
    () =>
      isReact
        ? (reactComponentName(artifact.code) ?? displayReactFallbackTitle(artifact.title))
        : null,
    [artifact.code, artifact.title, isReact],
  );
  const open = (view: FileViewMode) =>
    isReact && reactTitle !== null
      ? openReactInBrowser({
          key: artifact.id,
          name: getArtifactFilename({ title: reactTitle }, lang),
          code: artifact.code,
          view,
        })
      : openArtifactInBrowser(artifact, view);
  // Once per mount, and only when the page is complete.
  const chatActive = useChatActive();
  const autoOpenAttemptedRef = useRef(false);

  useEffect(() => {
    if (!chatActive || isReact) return;
    if (!autoOpen || isStreaming || autoOpenAttemptedRef.current) return;
    if (artifact.code.trim().length === 0) return;
    autoOpenAttemptedRef.current = true;
    if (hasAutoOpenedArtifact(artifact.id)) return;
    rememberAutoOpenedArtifact(artifact.id);
    openArtifactInBrowser(artifact, "preview");
  }, [artifact, autoOpen, chatActive, isReact, isStreaming]);

  const pageTitle =
    reactTitle ?? htmlDocumentTitle(artifact.code) ?? displayFallbackTitle(artifact.title);
  const filename = isReact
    ? getArtifactFilename({ title: pageTitle }, lang)
    : getArtifactFilename({ title: pageTitle });
  const showing = shownView !== null;
  const toggle = (view: FileViewMode) => {
    if (shownView === view) {
      useBrowserStore.getState().closePanel();
      return;
    }
    open(view);
  };
  const download = () =>
    void downloadFile(
      artifact.code,
      filename,
      isReact ? "text/plain;charset=utf-8" : "text/html;charset=utf-8",
    ).catch((error) => {
      if (!isDownloadCancelled(error)) {
        toast.error(isReact ? "Couldn't save the code." : "Couldn't save the HTML.");
      }
    });
  const copy = () =>
    void copyToClipboard(artifact.code).then(
      (ok) => ok && toast.success(isReact ? "Code copied" : "HTML copied"),
    );
  const openDefault = () =>
    void openInDefaultBrowser(isReact ? reactPage(artifact.code, lang, pageTitle) : artifact.code);

  return (
    <div
      data-chat-tool-call={sourceToolCallId ?? undefined}
      data-chat-snippet={source === "fence" ? "" : undefined}
      className={cn("my-2 w-full max-w-xl", className)}
    >
      <div
        className={cn(
          ARTIFACT_CARD_SURFACE_CLASS,
          !isStreaming && ARTIFACT_CARD_HOVER_CLASS,
        )}
      >
        {isStreaming ? (
          <span
            aria-hidden={true}
            className="artifact-card-shimmer pointer-events-none absolute inset-0 z-0 motion-reduce:hidden"
          />
        ) : null}
        <button
          type="button"
          disabled={isStreaming}
          onClick={() => toggle("preview")}
          // State rides on aria-expanded, not the name: the startup-bundle harness counts cards by name.
          aria-expanded={shownView === "preview"}
          aria-label={`Open ${artifact.title} preview`}
          className={ARTIFACT_CARD_OVERLAY_CLASS}
        />
        <span
          aria-hidden={true}
          className={ARTIFACT_CARD_ICON_DISC_CLASS}
        >
          <HugeiconsIcon
            icon={isReact ? CodeXmlIcon : InternetIcon}
            strokeWidth={1.75}
            className="size-6 text-control-accent"
          />
        </span>
        <span className={ARTIFACT_CARD_TEXT_CLASS}>
          <span className={ARTIFACT_CARD_TITLE_CLASS}>
            {pageTitle}
          </span>
          <span className={ARTIFACT_CARD_SUBTITLE_CLASS}>
            {isStreaming ? (
              <span className="shimmer motion-reduce:animate-none">Generating…</span>
            ) : isReact ? (
              reactUnavailable ? "React preview · Needs Node.js" : "React preview"
            ) : (
              "HTML preview"
            )}
          </span>
        </span>
        <div
          className={cn(
            ARTIFACT_CARD_SPLIT_CLASS,
            isStreaming && "opacity-50",
          )}
        >
          <button
            type="button"
            disabled={isStreaming}
            onClick={() => open("preview")}
            aria-pressed={showing}
            className={ARTIFACT_CARD_SPLIT_PRIMARY_CLASS}
          >
            Open in
          </button>
          <DropdownMenu>
            <DropdownMenuTrigger asChild={true}>
              <button
                type="button"
                disabled={isStreaming}
                aria-label="More ways to open"
                className={ARTIFACT_CARD_SPLIT_TRIGGER_CLASS}
              >
                <HugeiconsIcon
                  icon={ChevronDownStandardIcon}
                  strokeWidth={1.75}
                  className="size-4"
                />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent
              align="end"
              sideOffset={8}
              className={ARTIFACT_CARD_MENU_CLASS}
            >
              <DropdownMenuItem onSelect={() => open("preview")}>
                <MenuGlyph icon={InternetIcon} />
                Unsloth Browser
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={openDefault}>
                <MenuGlyph icon={LinkSquare02Icon} />
                Default browser
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => open("source")}>
                {/* </> draws small, so one size up. */}
                <MenuGlyph icon={CodeXmlIcon} className="size-4.5" />
                Code view
              </DropdownMenuItem>
              <DropdownMenuSeparator />
              <DropdownMenuItem onSelect={copy}>
                <MenuGlyph icon={Copy01Icon} />
                {isReact ? "Copy code" : "Copy HTML"}
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={download}>
                <MenuGlyph icon={Download01Icon} />
                {isReact ? "Download code" : "Download HTML"}
              </DropdownMenuItem>
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </div>
    </div>
  );
}
