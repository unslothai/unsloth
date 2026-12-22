// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { embedSandboxImages, sandboxHtmlOrigins } from "@/components/assistant-ui/sandbox-html-images";
import { CodeSourceView } from "@/components/code-source-view";
import { DiffView } from "@/components/diff-view";
import { DocumentView, type FilePlace, MAX_DOCUMENT_PREVIEW_BYTES, decodeFileText, documentKind } from "@/components/file-viewer";
import { MarkdownPreview } from "@/components/markdown/markdown-preview";
import { Spinner } from "@/components/ui/spinner";
import {
  ArtifactHtmlFrame,
  ReactPreview,
  attachmentTextLanguage,
  truncateAttachmentPreviewText,
} from "@/features/chat";
import { useT } from "@/i18n";
import { decodeHtmlAttachmentBytes } from "@/features/chat/attachment-content";
import { MAX_HIGHLIGHT_CHARS } from "@/lib/markdown-plugins";
import { cn } from "@/lib/utils";
import { type ReactNode, useCallback, useEffect, useMemo, useState } from "react";
import { canShowFile, mediaKind, textFileKind } from "./file-kind";
import { filePlace, keepFilePlace } from "./file-places";
import { ImageView } from "./image-view";
import { registerArtifactFrame } from "./page-frame";
import { stageEditsPrompt } from "./stage-edits";
import { DEFAULT_FILE_VIEW, useBrowserStore } from "./store";
import { useTextPlace } from "./use-text-place";
import { VideoFile } from "./video-file";

// The preview shows at most 200,000 chars (4 bytes each at most): a 50 MB body is never decoded whole.
const MAX_TEXT_BYTES = 1024 * 1024;

function useObjectUrl(blob: Blob, enabled: boolean, svg: boolean): string | null {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    if (!enabled) return;
    if (svg) {
      // A data: URL, so an opened SVG can't run as a page on Studio's origin.
      let live = true;
      const reader = new FileReader();
      reader.onload = () => live && typeof reader.result === "string" && setUrl(reader.result);
      reader.readAsDataURL(new Blob([blob], { type: "image/svg+xml" }));
      return () => {
        live = false;
      };
    }
    const next = URL.createObjectURL(blob);
    // Created and revoked in the effect, so StrictMode never shows a revoked URL.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [blob, enabled, svg]);
  return url;
}

function Unavailable({ message }: { message: string }) {
  return <p className="m-auto max-w-sm px-6 text-center text-sm text-muted-foreground">{message}</p>;
}

// Wrapped lines hang past the number column (w-6 + mr-4).
const WRAP_CLASS =
  "[&_pre]:whitespace-pre-wrap! [&_pre]:break-words [&_code]:whitespace-pre-wrap! [&_.min-w-max]:min-w-0! [&_[data-streamdown=code-block]_code>span]:ps-10 [&_[data-streamdown=code-block]_code>span]:-indent-10 [&_[data-streamdown=code-block]_code>span]:before:indent-0";

function TextFile({
  blob,
  name,
  contentType,
  plainText,
  chatPage,
  scale,
  tabId,
  reloadNonce,
  diff,
}: {
  blob: Blob;
  name: string;
  contentType: string;
  plainText: boolean;
  chatPage: boolean;
  scale: number;
  tabId: string | undefined;
  reloadNonce: number;
  diff?: string;
}) {
  const t = useT();
  const [text, setText] = useState<string | null>(null);
  const [resolvedHtml, setResolvedHtml] = useState<string | null>(null);
  const view = useBrowserStore((state) => (tabId ? state.fileViews[tabId] : undefined)) ?? DEFAULT_FILE_VIEW;
  const requestEdits = useBrowserStore((state) => state.requestEdits);
  // HTML runs only once previewed, so opening to source does not run it.
  const [previewed, setPreviewed] = useState(view.mode === "preview");
  if (!previewed && view.mode === "preview") setPreviewed(true);
  const fileKind = textFileKind(name, contentType, plainText);
  // A React preview runs only in a tab of its own; anywhere else it is just its code.
  const kind = fileKind === "react" && !tabId ? "code" : fileKind;
  useEffect(() => {
    let active = true;
    // HTML runs whole: a cut document breaks its scripts and closing tags.
    const bytes = kind === "html" ? blob.size : MAX_TEXT_BYTES;
    void blob
      .slice(0, bytes)
      .arrayBuffer()
      .then((read) => {
        if (!active) return;
        const data = new Uint8Array(read);
        setText(kind === "html" ? decodeHtmlAttachmentBytes(data) : decodeFileText(data, name, blob.size > bytes));
      });
    return () => {
      active = false;
    };
  }, [blob, kind, name]);

  const origin = kind === "html" && previewed && sandboxHtmlOrigins.get(blob);
  useEffect(() => {
    if (!origin || text === null) return;
    const controller = new AbortController();
    const { signal } = controller;
    void embedSandboxImages(text, origin, authFetch, { signal })
      .catch(() => text)
      .then((html) => {
        if (!signal.aborted) setResolvedHtml(html);
      });
    return () => controller.abort();
  }, [text, origin, reloadNonce]);
  // A reload reruns the last page at once; changed images then rerun it with the new page.
  const previewHtml = origin ? resolvedHtml : text;
  // Stable: the frame reports its counts from an effect that depends on these.
  const onConsoleOpenChange = useCallback(
    (consoleOpen: boolean) => tabId && useBrowserStore.getState().setFileView(tabId, { consoleOpen }),
    [tabId],
  );
  const onOutputCountChange = useCallback(
    ({ errors }: { errors: number }) => tabId && useBrowserStore.getState().setFileView(tabId, { errorCount: errors }),
    [tabId],
  );
  const onFrameReady = useCallback(
    (frame: HTMLIFrameElement) => tabId ? registerArtifactFrame(tabId, frame) : undefined,
    [tabId],
  );
  const language = useMemo(() => {
    if (!text || text.length > MAX_HIGHLIGHT_CHARS) return null;
    if (kind === "html") return "html";
    if (kind === "markdown") return "markdown";
    return attachmentTextLanguage(name, null);
  }, [text, name, kind]);
  if (text === null) return <Spinner className="m-auto size-6" />;
  const changes = Boolean(diff) && view.mode === "changes";
  const diffView = changes ? <DiffPane diff={diff ?? ""} source={text} name={name} scale={scale} wrap={view.wrap} /> : null;
  const preview = truncateAttachmentPreviewText(text);
  const source = (kind === "html" || kind === "react" || kind === "markdown") && view.mode === "source";
  const sourceView = language ? (
    <div className={cn("size-full overflow-auto", view.wrap && WRAP_CLASS)} style={{ zoom: scale }}>
      <CodeSourceView code={preview.text} language={language} className="px-5 py-4" />
    </div>
  ) : (
    <pre
      style={{ zoom: scale }}
      className={cn(
        "size-full overflow-auto px-6 py-4 font-mono text-sm leading-relaxed select-text",
        kind === "text" || view.wrap ? "whitespace-pre-wrap break-words" : "whitespace-pre",
      )}
    >
      {preview.text}
    </pre>
  );
  // The preview holds only the start of a long file: say so, or it reads as all of it.
  const shown = (content: ReactNode) =>
    preview.truncated ? (
      <div className="flex size-full flex-col">
        <div className="min-h-0 flex-1">{content}</div>
        <p className="shrink-0 border-t border-border px-4 py-1.5 text-center text-ui-12 text-muted-foreground">
          {t("library.preview.documentTruncated")}
        </p>
      </div>
    ) : (
      content
    );
  if (kind === "react") {
    return (
      <>
        {previewed ? (
          <div className={cn("size-full overflow-auto", (source || changes) && "hidden")} style={{ zoom: scale }}>
            <ReactPreview
              onFrameReady={onFrameReady}
              source={text}
              lang={/\.jsx$/i.test(name) ? "jsx" : "tsx"}
              title={name}
              reloadNonce={reloadNonce}
              consoleOpen={view.consoleOpen}
              onConsoleOpenChange={tabId ? onConsoleOpenChange : undefined}
              onOutputCountChange={tabId ? onOutputCountChange : undefined}
              onFixWithModel={requestEdits ?? stageEditsPrompt}
            />
          </div>
        ) : null}
        {source ? shown(sourceView) : null}
        {diffView}
      </>
    );
  }
  // Same frame as the attachment preview: network stays off until the user allows it.
  if (kind === "html") {
    return (
      <>
        {/* Kept mounted behind the source, so the console keeps its output. */}
        {previewed && previewHtml === null && !source && !changes ? <Spinner className="m-auto size-6" /> : null}
        {previewed && previewHtml !== null ? (
          <div className={cn("size-full overflow-auto", (source || changes) && "hidden")} style={{ zoom: scale }}>
            <ArtifactHtmlFrame
              code={previewHtml}
              chatPreview={chatPage && !origin}
              onFrameReady={onFrameReady}
              title={name}
              fill={true}
              reloadNonce={reloadNonce}
              consoleOpen={view.consoleOpen}
              onConsoleOpenChange={tabId ? onConsoleOpenChange : undefined}
              onOutputCountChange={tabId ? onOutputCountChange : undefined}
              onFixWithModel={requestEdits ?? stageEditsPrompt}
            />
          </div>
        ) : null}
        {source ? shown(sourceView) : null}
        {diffView}
      </>
    );
  }
  if (diffView) return diffView;
  if (kind === "markdown" && !source) {
    return shown(
      <div className="size-full overflow-auto px-6" style={{ zoom: scale }}>
        <MarkdownPreview
          markdown={preview.text}
          defer={true}
          className="mx-auto max-h-none max-w-3xl select-text overflow-visible border-0 bg-transparent px-2 py-4 text-ui-15p5"
        />
      </div>,
    );
  }
  return shown(sourceView);
}

function DiffPane({ diff, source, name, scale, wrap }: { diff: string; source?: string; name: string; scale: number; wrap: boolean }) {
  return (
    <div className={cn("size-full overflow-auto", wrap && WRAP_CLASS)} style={{ zoom: scale }}>
      <DiffView diff={diff} source={source} name={name} wrap={wrap} />
    </div>
  );
}

export function FileView({
  blob,
  name,
  contentType,
  plainText = false,
  chatPage = false,
  scale = 1,
  tabId,
  reloadNonce = 0,
  saved = false,
  diff,
  place,
}: {
  blob: Blob;
  name: string;
  contentType: string;
  plainText?: boolean;
  chatPage?: boolean;
  scale?: number;
  tabId?: string;
  reloadNonce?: number;
  saved?: boolean;
  diff?: string;
  /** Names the file, so it opens where it was left; `lasting` when it can be opened again by that name. */
  place?: { key: string; lasting: boolean };
}) {
  const t = useT();
  const media = plainText || saved ? null : mediaKind(name, contentType);
  const docKind = plainText || saved ? null : documentKind(name, contentType);
  const svg = media === "image" && (/^image\/svg\+xml\b/i.test(contentType) || /\.svg$/i.test(name));
  const src = useObjectUrl(blob, media !== null, svg);
  const [failed, setFailed] = useState(false);
  const pageTarget = useBrowserStore((state) => (tabId ? state.fileViews[tabId]?.pageTarget : undefined));
  const view = useBrowserStore((state) => (tabId ? state.fileViews[tabId] : undefined)) ?? DEFAULT_FILE_VIEW;
  const marking = useBrowserStore((state) => Boolean(tabId) && state.annotateTabId === tabId);
  const zoomImage = useCallback(
    (next: number) => tabId && useBrowserStore.getState().setZoom(tabId, next),
    [tabId],
  );
  const dropPageTarget = useCallback(
    () => tabId && useBrowserStore.getState().setFileView(tabId, { pageTarget: null }),
    [tabId],
  );
  const placeKey = place?.key;
  const lasting = place?.lasting ?? false;
  const [startAt] = useState(() => (placeKey ? filePlace(placeKey) : undefined));
  const onPlace = useCallback(
    (at: FilePlace) => placeKey && keepFilePlace(placeKey, at, lasting),
    [placeKey, lasting],
  );
  const [textRoot, setTextRoot] = useState<HTMLDivElement | null>(null);
  useTextPlace(textRoot, placeKey && `${placeKey} ${view.mode}`, lasting);

  if (diff && view.mode === "changes" && (docKind || media)) {
    return <DiffPane diff={diff} name={name} scale={scale} wrap={view.wrap} />;
  }
  if (docKind) {
    if (blob.size > MAX_DOCUMENT_PREVIEW_BYTES) return <Unavailable message={t("library.preview.cannotPreview")} />;
    return (
      <div className="flex size-full min-h-0 flex-col">
        <DocumentView
          file={blob}
          kind={docKind}
          name={name}
          contentType={contentType}
          scale={scale}
          pageTarget={pageTarget ?? undefined}
          onPageTargetDone={dropPageTarget}
          startAt={startAt}
          onPlace={onPlace}
        />
      </div>
    );
  }
  if (media) {
    if (!src) return <Spinner className="m-auto size-6" />;
    if (failed) return <Unavailable message={t("library.preview.cannotPreview")} />;
    if (media === "image") {
      return (
        <ImageView
          src={src}
          name={name}
          scale={scale}
          onScale={tabId ? zoomImage : undefined}
          onError={() => setFailed(true)}
          draggable={!marking}
        />
      );
    }
    if (media === "video") {
      return <VideoFile src={src} name={name} tabId={tabId} onError={() => setFailed(true)} />;
    }
    return (
      <div className="m-auto w-full max-w-lg px-6">
        {/* biome-ignore lint/a11y/useMediaCaption: user audio has no captions */}
        <audio src={src} controls onError={() => setFailed(true)} className="w-full" />
      </div>
    );
  }
  if (!saved && (plainText || canShowFile(name, contentType))) {
    return (
      <div ref={setTextRoot} className="flex size-full min-h-0 flex-col">
        <TextFile
          blob={blob}
          name={name}
          contentType={contentType}
          plainText={plainText}
          chatPage={chatPage}
          scale={scale}
          tabId={tabId}
          reloadNonce={reloadNonce}
          diff={diff}
        />
      </div>
    );
  }
  return <Unavailable message={t("browser.cannotShowFile")} />;
}
