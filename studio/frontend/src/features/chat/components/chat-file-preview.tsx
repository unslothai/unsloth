// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { loadSandboxFile } from "@/components/assistant-ui/link-context-menu";
import { useSandboxImage } from "@/components/assistant-ui/use-sandbox-image";
import { CodeSourceView } from "@/components/code-source-view";
import { Button } from "@/components/ui/button";
import { type TranslationKey, useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import {
  ArrowLeft01Icon,
  ArrowRight01Icon,
  Cancel01Icon,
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
import { ChatFileIcon } from "./chat-file-icon";

const SURFACE =
  "min-h-0 overflow-hidden rounded-xl border border-wash-8 bg-background";
const BODY_HEIGHT =
  "h-[min(45dvh,calc(18rem*var(--ui-space-scale,1)))] sm:h-auto sm:flex-1";
// Transparent images read as images, not as holes in the panel.
const CHECKERBOARD =
  "bg-[conic-gradient(var(--checker)_25%,transparent_0_50%,var(--checker)_0_75%,transparent_0)] bg-size-[16px_16px] [--checker:color-mix(in_srgb,var(--foreground)_5%,transparent)]";

function Notice({ message }: { message: TranslationKey }) {
  const t = useT();
  return (
    <output className="m-auto max-w-64 px-4 text-center text-ui-12 text-muted-foreground">
      {t(message)}
    </output>
  );
}

function PreviewImage({ file, source }: { file: ChatFile; source: string }) {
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
        CHECKERBOARD,
        "grid grid-cols-[minmax(0,1fr)] grid-rows-[minmax(0,1fr)] place-items-center p-3",
      )}
    >
      {src && !message ? (
        <img
          src={src}
          alt={file.name}
          draggable={false}
          className="size-full rounded-md object-contain"
          onError={() => setFailedSrc(src)}
        />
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

function PreviewText({
  file,
  kind,
  htmlView,
}: {
  file: ChatFile;
  kind: "html" | "text";
  htmlView: "preview" | "code";
}) {
  const state = useFileText(file);
  const language =
    kind === "html"
      ? "html"
      : (attachmentTextLanguage(file.sandbox?.name ?? file.name, null) ??
        "text");
  let body: ReactNode;
  if (state.status === "loading") {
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
  } else if (kind === "html" && htmlView === "preview") {
    body = (
      <ArtifactHtmlFrame code={state.text} title={file.name} fill={true} />
    );
  } else {
    body = (
      <CodeSourceView
        code={state.text}
        language={language}
        className="px-3 py-2.5 [&_[data-streamdown=code-block-header]]:hidden"
      />
    );
  }
  return (
    <div className={cn(SURFACE, BODY_HEIGHT, "flex flex-col [&>*]:flex-1")}>
      {body}
    </div>
  );
}

function ViewToggle({
  value,
  onChange,
}: {
  value: "preview" | "code";
  onChange: (value: "preview" | "code") => void;
}) {
  const t = useT();
  return (
    <div className="flex shrink-0 items-center rounded-lg bg-wash-5 p-0.5">
      {(["preview", "code"] as const).map((option) => (
        <button
          key={option}
          type="button"
          aria-pressed={value === option}
          onClick={() => onChange(option)}
          className="rounded-md px-2 py-0.5 text-ui-12 font-medium text-muted-foreground transition-colors hover:text-foreground focus-visible:ring-1 focus-visible:ring-ring focus-visible:outline-none aria-pressed:bg-background aria-pressed:text-foreground aria-pressed:shadow-xs"
        >
          {t(
            option === "preview"
              ? "library.preview.preview"
              : "library.preview.code",
          )}
        </button>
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
  const [htmlView, setHtmlView] = useState<"preview" | "code">("preview");
  if (kind === null) return null;
  const source = kind === "image" ? chatFilePreviewSource(file) : null;
  if (kind === "image" && source === null) return null;
  // A rewrite keeps the id and URL; the new messageId remounts it to fetch again.
  const bodyKey = JSON.stringify([file.id, file.messageId]);

  return (
    <section
      aria-label={file.name}
      className="flex min-w-0 flex-col gap-2 p-2 sm:absolute sm:inset-0"
    >
      <header className="flex min-h-9 items-center gap-2.5 ps-1">
        <ChatFileIcon file={file} />
        <div className="min-w-0 flex-1">
          <p
            title={file.name}
            dir="auto"
            className="truncate text-ui-13 font-medium leading-tight"
            aria-live="polite"
          >
            {file.name}
          </p>
          {meta && (
            <p className="truncate text-ui-11 tabular-nums text-muted-foreground">
              {meta}
            </p>
          )}
        </div>
        {kind === "html" && (
          <ViewToggle value={htmlView} onChange={setHtmlView} />
        )}
        <div className="flex shrink-0 items-center">
          {actions}
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            className="size-7 rounded-lg text-muted-foreground hover:text-foreground"
            aria-label={t("imageViewer.close")}
            onClick={onClose}
          >
            <HugeiconsIcon icon={Cancel01Icon} className="size-4" />
          </Button>
        </div>
      </header>
      {kind === "image" && source !== null ? (
        <PreviewImage key={bodyKey} file={file} source={source} />
      ) : (
        <PreviewText
          key={bodyKey}
          file={file}
          kind={kind === "html" ? "html" : "text"}
          htmlView={htmlView}
        />
      )}
      {count > 1 && (
        <div className="flex items-center justify-center gap-1">
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            className="size-7 rounded-lg text-muted-foreground hover:text-foreground aria-disabled:pointer-events-none aria-disabled:opacity-40"
            aria-label={t("imageViewer.previous")}
            // Not disabled: a button disabled under focus drops focus to the page.
            aria-disabled={index === 0}
            onClick={onPrevious}
          >
            <HugeiconsIcon
              icon={ArrowLeft01Icon}
              className="size-4 rtl:-scale-x-100"
            />
          </Button>
          <span
            dir="ltr"
            className="min-w-12 text-center text-ui-11 tabular-nums text-muted-foreground"
          >
            {(index + 1).toLocaleString(locale)} /{" "}
            {count.toLocaleString(locale)}
          </span>
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            className="size-7 rounded-lg text-muted-foreground hover:text-foreground aria-disabled:pointer-events-none aria-disabled:opacity-40"
            aria-label={t("imageViewer.next")}
            aria-disabled={index === count - 1}
            onClick={onNext}
          >
            <HugeiconsIcon
              icon={ArrowRight01Icon}
              className="size-4 rtl:-scale-x-100"
            />
          </Button>
        </div>
      )}
    </section>
  );
}
