// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { loadSandboxFile } from "@/components/assistant-ui/link-context-menu";
import { useSandboxImage } from "@/components/assistant-ui/use-sandbox-image";
import { CodeSourceView } from "@/components/code-source-view";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  ArrowDown01Icon,
  ArrowUp01Icon,
  Cancel01Icon,
  CodeXmlIcon,
  GitCompareIcon,
  ViewIcon,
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

const SURFACE = "min-h-0 overflow-hidden border-t bg-background";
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
        "grid grid-cols-[minmax(0,1fr)] grid-rows-[minmax(0,1fr)] bg-muted/40",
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

const VIEW_ICONS: Record<TextView, typeof ViewIcon> = {
  preview: ViewIcon,
  code: CodeXmlIcon,
  changes: GitCompareIcon,
};

const VIEW_LABELS: Record<TextView, TranslationKey> = {
  preview: "library.preview.preview",
  code: "library.preview.code",
  changes: "chatFiles.changes",
};

/** The browser file bar's Preview / Source tabs, inside the name pill. */
function ViewTabs({
  views,
  value,
  onChange,
}: {
  views: TextView[];
  value: TextView;
  onChange: (view: TextView) => void;
}) {
  const t = useT();
  return (
    <div role="tablist" className="flex shrink-0 items-center gap-0.5">
      {views.map((view) => (
        <Tooltip key={view}>
          <TooltipTrigger asChild={true}>
            <button
              type="button"
              role="tab"
              aria-selected={value === view}
              aria-label={t(VIEW_LABELS[view])}
              onClick={() => onChange(view)}
              className={cn(
                "flex size-6 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring",
                value === view
                  ? "bg-background text-foreground shadow-sm dark:bg-card"
                  : "hover:text-foreground",
              )}
            >
              <HugeiconsIcon
                icon={VIEW_ICONS[view]}
                strokeWidth={1.75}
                className="size-3.5"
              />
            </button>
          </TooltipTrigger>
          <TooltipContent
            side="bottom"
            sideOffset={6}
            className="tooltip-compact"
          >
            {t(VIEW_LABELS[view])}
          </TooltipContent>
        </Tooltip>
      ))}
    </div>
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
  const views: TextView[] = [
    ...(kind === "html" ? (["preview"] as const) : []),
    ...(edited ? (["changes"] as const) : []),
    ...(kind === "html" || edited ? (["code"] as const) : []),
  ];
  const shown: TextView = views.includes(view) ? view : (views[0] ?? "code");
  const source = kind === "image" ? chatFilePreviewSource(file) : null;
  if (kind === "image" && source === null) return null;
  // A rewrite keeps the id and URL; the new messageId remounts it to fetch again.
  const bodyKey = JSON.stringify([file.id, file.messageId]);
  const position = `${(index + 1).toLocaleString(locale)} / ${count.toLocaleString(locale)}`;

  return (
    <section
      aria-label={file.name}
      className="flex min-w-0 flex-col sm:absolute sm:inset-0"
    >
      <header className="flex shrink-0 items-center gap-1 p-2">
        {count > 1 && (
          <div className="flex shrink-0 items-center gap-0.5">
            <button
              type="button"
              aria-label={`${t("imageViewer.previous")} (${position})`}
              // Not disabled: a button disabled under focus drops focus to the page.
              aria-disabled={index === 0}
              onClick={onPrevious}
              className={cn(
                CHAT_FILE_ICON_BUTTON,
                "text-foreground aria-disabled:pointer-events-none aria-disabled:opacity-30",
              )}
            >
              <HugeiconsIcon
                icon={ArrowUp01Icon}
                strokeWidth={1.75}
                className="size-4"
              />
            </button>
            <button
              type="button"
              aria-label={`${t("imageViewer.next")} (${position})`}
              aria-disabled={index === count - 1}
              onClick={onNext}
              className={cn(
                CHAT_FILE_ICON_BUTTON,
                "text-foreground aria-disabled:pointer-events-none aria-disabled:opacity-30",
              )}
            >
              <HugeiconsIcon
                icon={ArrowDown01Icon}
                strokeWidth={1.75}
                className="size-4"
              />
            </button>
          </div>
        )}
        {/* The browser's address pill, holding the file instead of a URL. */}
        <div className="flex h-8 min-w-0 flex-1 items-center gap-2 rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] ps-3 pe-1">
          <ChatFileIcon file={file} />
          <p
            title={file.name}
            dir="auto"
            aria-live="polite"
            className="min-w-0 truncate text-ui-13"
          >
            {file.name}
          </p>
          {meta && (
            <span className="min-w-0 flex-1 truncate text-xs tabular-nums text-muted-foreground">
              {meta}
            </span>
          )}
          {views.length > 1 && (
            <ViewTabs views={views} value={shown} onChange={setView} />
          )}
        </div>
        <div className="flex shrink-0 items-center gap-0.5">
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
    </section>
  );
}
