// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { CodeToggleIcon } from "@/components/assistant-ui/code-toggle-icon";
import { loadSandboxFile } from "@/components/assistant-ui/link-context-menu";
import { useSandboxImage } from "@/components/assistant-ui/use-sandbox-image";
import { CodeSourceView } from "@/components/code-source-view";
import { Button } from "@/components/ui/button";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { PlayIcon } from "@/lib/play-icon";
import { cn } from "@/lib/utils";
import {
  ArrowDown01Icon,
  ArrowUp01Icon,
  Cancel01Icon,
  GitCompareIcon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useEffect, useMemo, useState } from "react";
import { ArtifactHtmlFrame } from "../artifacts/html-frame";
import { attachmentTextLanguage } from "../attachment-content";
import { MAX_CHAT_IMAGE_BYTES } from "../image-normalize";
import {
  type ChatFilePreviewKind,
  MAX_TEXT_PREVIEW_BYTES,
  chatFilePreviewSource,
  inlineImageExceedsLimit,
} from "../lib/chat-file-preview-source";
import type { ChatFile } from "../lib/chat-files";
import { CHAT_FILE_ICON_BUTTON, ChatFileIcon } from "./chat-file-icon";

const SURFACE = "min-h-0 overflow-hidden rounded-lg border bg-background";
const BODY_HEIGHT =
  "h-[min(45dvh,calc(18rem*var(--ui-space-scale,1)))] sm:h-auto sm:flex-1";
function Notice({ message }: { message: TranslationKey }) {
  const t = useT();
  return (
    <output className="m-auto max-w-64 px-4 text-center text-ui-12 text-muted-foreground">
      {t(message)}
    </output>
  );
}

function PreviewImage({ file, source }: { file: ChatFile; source: string }) {
  const t = useT();
  const [zoomed, setZoomed] = useState(false);
  const inlineSource = file.sandbox ? null : source;
  const inlineTooLarge = useMemo(
    () =>
      inlineSource !== null &&
      inlineImageExceedsLimit(inlineSource, MAX_CHAT_IMAGE_BYTES),
    [inlineSource],
  );
  const tooLarge =
    (file.sizeBytes ?? 0) > MAX_CHAT_IMAGE_BYTES || inlineTooLarge;
  const { ref, state } = useSandboxImage<HTMLDivElement>(
    file.sandbox && !tooLarge ? source : null,
    undefined,
    MAX_CHAT_IMAGE_BYTES,
  );
  const src = state.status === "loaded" ? state.url : inlineSource;
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  let message: TranslationKey | undefined;
  if (tooLarge || (state.status === "failed" && state.tooLarge)) {
    message = "library.preview.tooLargeToPreview";
  } else if (state.status === "failed" || (src !== null && failedSrc === src)) {
    message = "imageViewer.failed";
  }

  return (
    <div
      ref={ref}
      className={cn(
        SURFACE,
        BODY_HEIGHT,
        "grid grid-cols-[minmax(0,1fr)] grid-rows-[minmax(0,1fr)] bg-muted/50",
        zoomed ? "overflow-auto" : "place-items-center p-3",
      )}
    >
      {src && !message ? (
        // Click toggles between fitting the panel and the image's own pixels.
        <button
          type="button"
          aria-label={t(zoomed ? "imageViewer.zoomOut" : "imageViewer.zoomIn")}
          aria-pressed={zoomed}
          onClick={() => setZoomed((value) => !value)}
          className={cn(
            "focus-visible:ring-1 focus-visible:ring-ring focus-visible:outline-none",
            zoomed ? "m-auto cursor-zoom-out" : "size-full cursor-zoom-in",
          )}
        >
          <img
            src={src}
            alt={file.name}
            draggable={false}
            className={cn(
              "rounded-md",
              zoomed ? "max-w-none" : "size-full object-contain",
            )}
            onError={() => setFailedSrc(src)}
          />
        </button>
      ) : (
        <Notice message={message ?? "common.loading"} />
      )}
    </div>
  );
}

type TextState =
  | { status: "loading" }
  | { status: "loaded"; text: string }
  | { status: "failed"; tooLarge: boolean };

function useFileText(file: ChatFile): TextState {
  const inline = file.text;
  const sessionId = inline == null ? file.sandbox?.sessionId : undefined;
  const name = file.sandbox?.name;
  const [loaded, setLoaded] = useState<TextState>({ status: "loading" });
  useEffect(() => {
    if (!sessionId || !name) return;
    let live = true;
    loadSandboxFile(sessionId, name)
      .then(async (blob): Promise<TextState> => {
        if (blob.size > MAX_TEXT_PREVIEW_BYTES) {
          return { status: "failed", tooLarge: true };
        }
        const text = await blob.text();
        // A NUL in the head means a binary file with a text-looking name.
        return text.slice(0, 4096).includes("\u0000")
          ? { status: "failed", tooLarge: false }
          : { status: "loaded", text };
      })
      .catch((): TextState => ({ status: "failed", tooLarge: false }))
      .then((next) => {
        if (live) setLoaded(next);
      });
    return () => {
      live = false;
    };
  }, [sessionId, name]);
  if (inline != null) return { status: "loaded", text: inline };
  return loaded;
}

type TextView = "preview" | "code" | "changes";

const CODE_CLASS = "px-3 py-2.5 [&_[data-streamdown=code-block-header]]:hidden";

function PreviewText({
  file,
  kind,
  view,
}: {
  file: ChatFile;
  kind: "html" | "text";
  view: TextView;
}) {
  const state = useFileText(file);
  const language =
    kind === "html"
      ? "html"
      : (attachmentTextLanguage(file.sandbox?.name ?? file.name, null) ??
        "text");
  let body: ReactNode;
  if (view === "changes" && file.edits?.length) {
    body = (
      <CodeSourceView
        code={file.edits.join("\n")}
        language="diff"
        className={CODE_CLASS}
      />
    );
  } else if (state.status === "loading") {
    body = <Notice message="common.loading" />;
  } else if (state.status === "failed") {
    body = (
      <Notice
        message={
          state.tooLarge
            ? "library.preview.tooLargeToPreview"
            : "library.preview.cannotPreview"
        }
      />
    );
  } else if (kind === "html" && view === "preview") {
    body = (
      <ArtifactHtmlFrame code={state.text} title={file.name} fill={true} />
    );
  } else {
    body = (
      <CodeSourceView
        code={state.text}
        language={language}
        className={CODE_CLASS}
      />
    );
  }
  return (
    <div className={cn(SURFACE, BODY_HEIGHT, "flex flex-col [&>*]:flex-1")}>
      {body}
    </div>
  );
}

function ViewButton({
  label,
  active,
  onClick,
  children,
}: {
  label: string;
  active: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={label}
          aria-pressed={active}
          onClick={onClick}
          className={cn(
            CHAT_FILE_ICON_BUTTON,
            active && "bg-accent text-foreground",
          )}
        >
          {children}
        </button>
      </TooltipTrigger>
      <TooltipContent side="bottom" sideOffset={6} className="tooltip-compact">
        {label}
      </TooltipContent>
    </Tooltip>
  );
}

export function ChatFilePreview({
  file,
  kind,
  meta,
  actions,
  index,
  count,
  onPrevious,
  onNext,
  onClose,
}: {
  file: ChatFile;
  kind: ChatFilePreviewKind | null;
  meta?: string;
  actions?: ReactNode;
  index: number;
  count: number;
  onPrevious: () => void;
  onNext: () => void;
  onClose: () => void;
}) {
  const t = useT();
  const locale = useLocale();
  // An edited file opens on what changed; a page on its rendering.
  const [view, setView] = useState<TextView>(() =>
    file.edits?.length ? "changes" : "preview",
  );
  if (kind === null) return null;
  const edited = kind !== "image" && Boolean(file.edits?.length);
  const shown: TextView =
    view === "changes" && !edited
      ? "preview"
      : view === "preview" && kind !== "html"
        ? "code"
        : view;
  const source = kind === "image" ? chatFilePreviewSource(file) : null;
  if (kind === "image" && source === null) return null;
  // A rewrite keeps the id and URL; the new messageId remounts it to fetch again.
  const bodyKey = JSON.stringify([file.id, file.messageId]);

  return (
    <section
      aria-label={file.name}
      className="flex min-w-0 flex-col gap-2.5 p-3 sm:absolute sm:inset-0"
    >
      <header className="flex min-h-9 items-center gap-2.5 ps-3">
        <ChatFileIcon file={file} />
        <div className="min-w-0 flex-1">
          <p
            title={file.name}
            dir="auto"
            className="truncate text-sm font-medium leading-tight"
            aria-live="polite"
          >
            {file.name}
          </p>
          {meta && (
            <p className="truncate text-xs tabular-nums text-muted-foreground">
              {meta}
            </p>
          )}
        </div>
        <div className="flex shrink-0 items-center">
          {edited && (
            <ViewButton
              label={t("chatFiles.changes")}
              active={shown === "changes"}
              onClick={() => setView("changes")}
            >
              <HugeiconsIcon
                icon={GitCompareIcon}
                strokeWidth={1.75}
                className="size-4"
              />
            </ViewButton>
          )}
          {(kind === "html" || edited) && (
            <ViewButton
              label={t("library.preview.code")}
              active={shown === "code"}
              onClick={() => setView("code")}
            >
              <CodeToggleIcon className="size-4" />
            </ViewButton>
          )}
          {kind === "html" && (
            <ViewButton
              label={t("library.preview.preview")}
              active={shown === "preview"}
              onClick={() => setView("preview")}
            >
              <PlayIcon strokeWidth={1.75} className="size-4" />
            </ViewButton>
          )}
          {actions}
          <button
            type="button"
            className={CHAT_FILE_ICON_BUTTON}
            aria-label={t("imageViewer.close")}
            onClick={onClose}
          >
            <HugeiconsIcon
              icon={Cancel01Icon}
              strokeWidth={1.75}
              className="size-4"
            />
          </button>
        </div>
      </header>
      {kind === "image" && source !== null ? (
        <PreviewImage key={bodyKey} file={file} source={source} />
      ) : (
        <PreviewText
          key={bodyKey}
          file={file}
          kind={kind === "html" ? "html" : "text"}
          view={shown}
        />
      )}
      {count > 1 && (
        <div className="flex items-center justify-center gap-2">
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            aria-label={t("imageViewer.previous")}
            // Not disabled: a button disabled under focus drops focus to the page.
            aria-disabled={index === 0}
            className="aria-disabled:pointer-events-none aria-disabled:opacity-50"
            onClick={onPrevious}
          >
            <HugeiconsIcon icon={ArrowUp01Icon} className="size-4" />
          </Button>
          <span
            dir="ltr"
            className="text-xs tabular-nums text-muted-foreground"
          >
            {(index + 1).toLocaleString(locale)} /{" "}
            {count.toLocaleString(locale)}
          </span>
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            aria-label={t("imageViewer.next")}
            aria-disabled={index === count - 1}
            className="aria-disabled:pointer-events-none aria-disabled:opacity-50"
            onClick={onNext}
          >
            <HugeiconsIcon icon={ArrowDown01Icon} className="size-4" />
          </Button>
        </div>
      )}
    </section>
  );
}
