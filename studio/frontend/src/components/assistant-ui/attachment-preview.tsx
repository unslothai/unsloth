// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";


import {
  AttachmentBrowserOpenProvider,
  AttachmentFileContextMenu,
} from "@/components/assistant-ui/attachment-browser-open";
import {
  AttachmentDocumentDialog,
  AttachmentTrigger,
  AttachmentViewer,
} from "@/components/assistant-ui/attachment-document-dialog";
import {
  ATTACHMENT_PAGE_SCALES,
  attachmentViewerMeta,
} from "@/components/assistant-ui/attachment-viewer-meta";
import { AudioPlayer } from "@/components/assistant-ui/audio-player";
import { CodeToggleIcon } from "@/components/assistant-ui/code-toggle-icon";
import {
  type AttachmentVideoPart,
} from "@/components/assistant-ui/attachment-selection";
import { keepsOriginal, sentFile, sentText } from "@/components/assistant-ui/sent-attachment-file";
import {
  type AttachmentSource,
  useAttachmentSource,
} from "@/components/assistant-ui/use-attachment-source";
import { CodeSourceView } from "@/components/code-source-view";
import { openSessionImage, useSessionImages } from "@/components/assistant-ui/session-images";
import type { ViewerImage } from "@/components/image-viewer";
import { ScaleMenu } from "@/components/media-viewer";
import { Spinner } from "@/components/ui/spinner";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import {
  type AttachmentText,
  ArtifactHtmlFrame,
  attachmentAudioSrc,
  attachmentTextLanguage,
  countAttachmentTextLines,
  isMcpToolOnly,
  parseAttachmentText,
  readAttachmentText,
  replacePhoto,
  truncateAttachmentPreviewText,
} from "@/features/chat";
import { uploadLibraryFiles } from "@/features/library";
import { useT } from "@/i18n";
import { MAX_HIGHLIGHT_CHARS } from "@/lib/markdown-plugins";
import { urlToBlob } from "@/lib/native-files";
import { cn } from "@/lib/utils";
import { useAui, useAuiState } from "@assistant-ui/react";
import { HugeiconsIcon } from "@hugeicons/react";
import {
  type FC,
  type PropsWithChildren,
  type ReactNode,
  isValidElement,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { PlayIcon } from "@/lib/play-icon";

type TextPreviewState =
  | { status: "loading" }
  | { status: "error" }
  | ({ status: "ready" } & AttachmentText);

// Not .xhtml: the composer sends the backend parser's text for it, which must not render as markup.
const WEB_PAGE_NAME = /\.html?$/i;

const Zoomed: FC<{ scale: number; children: ReactNode }> = ({ scale, children }) => (
  <div className="size-full overflow-hidden">
    <div
      className="origin-top-left"
      style={{
        width: `${100 / scale}%`,
        height: `${100 / scale}%`,
        transform: `scale(${scale})`,
      }}
    >
      {children}
    </div>
  </div>
);

// Reused so a second star or project action does not save the composer image twice.
const savedComposerImages = new WeakMap<File, Promise<string>>();

const saveComposerImage = (file: File): Promise<string> => {
  let saved = savedComposerImages.get(file);
  if (!saved) {
    saved = uploadLibraryFiles({ files: [file] }, null).then(([id]) => {
      if (!id) throw new Error("The Library didn't keep the file.");
      return id;
    });
    savedComposerImages.set(file, saved);
    saved.catch(() => savedComposerImages.delete(file));
  }
  return saved;
};

const SessionImage: FC<PropsWithChildren<{ image: ViewerImage }>> = ({ children, image }) => {
  const ref = useRef<HTMLElement>(null);
  useSessionImages(ref, [image]);
  return (
    <AttachmentTrigger ref={ref} onOpen={() => ref.current && openSessionImage(ref.current, [image])}>
      {children}
    </AttachmentTrigger>
  );
};

const attachmentImage = ({ name, file }: AttachmentSource, src: string) => ({
  title: name || "Image",
  fileName: name || "attachment",
  load: () => (file ? Promise.resolve<Blob>(file) : urlToBlob(src)),
});

const ComposerImage: FC<PropsWithChildren<{ source: AttachmentSource; src: string }>> = ({
  children,
  source,
  src,
}) => {
  const t = useT();
  const aui = useAui();
  const id = useAuiState(({ attachment }) => attachment.id);
  const toolOnly = useAuiState(({ attachment }) => isMcpToolOnly(attachment));
  const { file } = source;
  const image = attachmentImage(source, src);
  return (
    <SessionImage
      image={{
        ...image,
        key: `composer:${id}`,
        unsent: true,
        libraryId: file ? () => saveComposerImage(file) : undefined,
        replace: (edit) => replacePhoto(() => aui.composer(), id, image.load, edit, toolOnly),
        remove: {
          label: t("imageViewer.removeFromMessage"),
          run: () => void aui.composer().attachment({ id }).remove(),
        },
      }}
    >
      {children}
    </SessionImage>
  );
};

// Must match _attachment_id in backend/core/library.py.
const attachmentItemId = (messageId: string, attachmentId: string): string =>
  `attachment:${encodeURIComponent(messageId).replace(
    /[!'()*]/g,
    (char) => `%${char.charCodeAt(0).toString(16).toUpperCase()}`,
  )}:${attachmentId}`;

const SentImage: FC<PropsWithChildren<{ source: AttachmentSource; src: string }>> = ({
  children,
  source,
  src,
}) => {
  const t = useT();
  const messageId = useAuiState(({ message }) => message.id);
  const attachmentId = useAuiState(({ attachment }) => attachment.id);
  const itemId = attachmentItemId(messageId, attachmentId);
  const image = attachmentImage(source, src);
  return (
    <SessionImage
      image={{
        ...image,
        key: itemId,
        libraryId: itemId,
        remove: {
          confirm: {
            title: t("library.dialog.deleteTitle", { name: image.title }),
            description: t("library.dialog.deleteAttachment"),
          },
          run: () =>
            import("@/features/library/store").then(({ removeLibraryItem }) => removeLibraryItem(itemId)),
        },
      }}
    >
      {children}
    </SessionImage>
  );
};

// Extraction starts only once the viewer opens: parsing every attachment up front stalls the composer.
const useAttachmentTextPreview = (
  enabled: boolean,
  file: File | undefined,
  name: string,
  contentType: string | undefined,
  text: string | undefined,
): TextPreviewState => {
  const [fileState, setFileState] = useState<TextPreviewState>({
    status: "loading",
  });
  const sentState = useMemo(
    (): TextPreviewState =>
      enabled
        ? { status: "ready", ...parseAttachmentText(text ?? "") }
        : { status: "loading" },
    [enabled, text],
  );

  useEffect(() => {
    if (!(enabled && file)) {
      return;
    }
    let active = true;
    readAttachmentText(file, name, contentType)
      .then((result) => {
        if (active) {
          setFileState({ status: "ready", ...result });
        }
      })
      .catch(() => {
        if (active) {
          setFileState({ status: "error" });
        }
      });
    return () => {
      active = false;
    };
  }, [enabled, file, name, contentType]);

  return file ? fileState : sentState;
};

const ViewButton: FC<{
  label: string;
  active: boolean;
  onClick: () => void;
  children: ReactNode;
}> = ({ label, active, onClick, children }) => (
  <Tooltip>
    <TooltipTrigger asChild={true}>
      <button
        type="button"
        aria-label={label}
        aria-pressed={active}
        onClick={onClick}
        className={cn(
          "flex size-9 shrink-0 items-center justify-center rounded-full outline-none transition-colors hover:bg-muted focus-visible:ring-2 focus-visible:ring-ring",
          active && "bg-muted",
        )}
      >
        {children}
      </button>
    </TooltipTrigger>
    <TooltipContent>{label}</TooltipContent>
  </Tooltip>
);

type TextDialogProps = PropsWithChildren<{ source: AttachmentSource; redactFromReload?: boolean }>;

const SentTextDialog: FC<TextDialogProps> = (props) => {
  const messageId = useAuiState(({ message }) => message.id);
  const attachmentId = useAuiState(({ attachment }) => attachment.id);
  return <AttachmentTextDialog {...props} asFile={() => sentFile(props.source, messageId, attachmentId)} />;
};

const AttachmentTextDialog: FC<TextDialogProps & { asFile?: () => Promise<File> }> = ({
  children,
  source,
  redactFromReload = false,
  asFile = () => Promise.resolve(source.file ?? sentText(source)),
}) => {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [opened, setOpened] = useState(false);
  const [scale, setScale] = useState(1);
  const [showCode, setShowCode] = useState(false);
  const state = useAttachmentTextPreview(
    opened,
    source.file,
    source.name,
    source.contentType,
    source.text,
  );
  const ready = state.status === "ready" ? state : null;
  const preview = useMemo(
    () => (ready ? truncateAttachmentPreviewText(ready.text) : undefined),
    [ready],
  );
  const truncated = Boolean(preview?.truncated || ready?.truncated);
  const language = useMemo(() => {
    if (!ready || !preview || preview.text.length > MAX_HIGHLIGHT_CHARS) return null;
    return attachmentTextLanguage(source.name, ready.label);
  }, [ready, preview, source.name]);
  // A page's own HTML renders; text pulled out of a document never does.
  const webPage = Boolean(ready && !ready.label && !truncated && WEB_PAGE_NAME.test(source.name));
  const meta = useMemo(() => {
    if (state.status === "error") return "This file could not be read";
    if (!ready || !preview) return "Reading file";
    // Count the capped text: splitting a sent attachment's full payload would stall the webview.
    const lines = countAttachmentTextLines(preview.text);
    return attachmentViewerMeta(
      source,
      source.file?.size,
      `${lines} ${lines === 1 ? "line" : "lines"}`,
      ready.label && `text extracted from ${ready.label}`,
      truncated && "preview truncated",
    );
  }, [state.status, ready, preview, source, truncated]);

  let body: ReactNode;
  if (!ready) {
    body =
      state.status === "error" ? (
        <p className="m-auto text-sm text-muted-foreground">This file could not be read.</p>
      ) : (
        <Spinner className="m-auto size-6" />
      );
  } else if (!preview?.text.trim()) {
    body = (
      <p className="m-auto text-sm text-muted-foreground">
        {truncated
          ? "No readable text in the part of this file the preview reads."
          : "No readable text in this file."}
      </p>
    );
  } else if (webPage && !showCode) {
    body = (
      <Zoomed scale={scale}>
        <ArtifactHtmlFrame code={preview.text} title={source.name} fill />
      </Zoomed>
    );
  } else {
    const code = truncated ? `${preview.text}\n\n…` : preview.text;
    body = (
      <Zoomed scale={scale}>
        {language || webPage ? (
          <CodeSourceView code={code} language={language ?? "html"} className="px-6 pb-6" />
        ) : (
          <pre className="size-full overflow-auto whitespace-pre-wrap break-words px-6 pb-6 font-mono text-sm leading-relaxed select-text">
            {code}
          </pre>
        )}
      </Zoomed>
    );
  }

  return (
    <AttachmentViewer
      trigger={children}
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        if (next) setOpened(true);
      }}
      source={source}
      meta={meta}
      media={false}
      noun="file"
      redactFromReload={redactFromReload}
      asFile={asFile}
      extra={
        <>
          <ScaleMenu
            value={scale}
            scales={ATTACHMENT_PAGE_SCALES}
            onChange={(value) => setScale(Number(value))}
          />
          {webPage && (
            <div className="mr-1 flex items-center gap-1">
              <ViewButton label={t("library.preview.code")} active={showCode} onClick={() => setShowCode(true)}>
                <CodeToggleIcon className="size-4.5" />
              </ViewButton>
              <ViewButton
                label={t("library.preview.preview")}
                active={!showCode}
                onClick={() => setShowCode(false)}
              >
                <PlayIcon strokeWidth={1.75} className="size-5" />
              </ViewButton>
            </div>
          )}
        </>
      }
    >
      {body}
    </AttachmentViewer>
  );
};

/** The only place a sent clip's data URL is built; deferred until open since the join copies the payload. */
const AttachmentAudioBody: FC<{ source: AttachmentSource }> = ({ source }) => {
  const src = useMemo(() => {
    if (source.src) {
      return source.src;
    }
    return source.audio
      ? attachmentAudioSrc(source.audio, source.contentType, source.name)
      : undefined;
  }, [source.src, source.audio, source.contentType, source.name]);

  return src ? (
    <div className="m-auto w-full max-w-lg px-6">
      <AudioPlayer src={src} filename={source.name || "attachment.wav"} />
    </div>
  ) : null;
};

const AttachmentAudioDialog: FC<
  PropsWithChildren<{ source: AttachmentSource; redactFromReload?: boolean }>
> = ({ children, source, redactFromReload = false }) => {
  const [open, setOpen] = useState(false);
  const { file, src, audio } = source;
  return (
    <AttachmentViewer
      trigger={children}
      open={open}
      onOpenChange={setOpen}
      source={source}
      meta={attachmentViewerMeta(source, file?.size)}
      media={false}
      noun="clip"
      redactFromReload={redactFromReload}
      load={
        file
          ? () => Promise.resolve(file)
          : src || audio
            ? () => urlToBlob(src ?? attachmentAudioSrc(audio!, source.contentType, source.name))
            : undefined
      }
    >
      <AttachmentAudioBody source={source} />
    </AttachmentViewer>
  );
};

const attachmentVideoSrc = (video: AttachmentVideoPart): string =>
  video.data.startsWith("data:") ? video.data : `data:${video.mimeType};base64,${video.data}`;

const AttachmentVideoBody: FC<{ source: AttachmentSource; onError: () => void }> = ({
  source,
  onError,
}) => {
  const src = useMemo(
    () => source.src ?? (source.video ? attachmentVideoSrc(source.video) : undefined),
    [source.src, source.video],
  );
  return src ? (
    <video src={src} controls autoPlay onError={onError} className="size-full object-contain" />
  ) : null;
};

const AttachmentVideoDialog: FC<
  PropsWithChildren<{ source: AttachmentSource; redactFromReload?: boolean }>
> = ({ children, source, redactFromReload = false }) => {
  const t = useT();
  const [open, setOpen] = useState(false);
  const [failed, setFailed] = useState(false);
  const { file, src, video } = source;
  return (
    <AttachmentViewer
      trigger={children}
      open={open}
      onOpenChange={setOpen}
      source={source}
      meta={attachmentViewerMeta(source, file?.size)}
      media={!failed}
      variant="lightbox"
      noun="video"
      redactFromReload={redactFromReload}
      load={
        file
          ? () => Promise.resolve(file)
          : src || video
            ? () => urlToBlob(src ?? attachmentVideoSrc(video!))
            : undefined
      }
    >
      {failed ? (
        <p className="m-auto text-sm text-muted-foreground">{t("library.preview.cannotPreview")}</p>
      ) : (
        <AttachmentVideoBody source={source} onError={() => setFailed(true)} />
      )}
    </AttachmentViewer>
  );
};

export const AttachmentPreviewDialog: FC<
  /** Composer attachments are local and unsent, so keep them out of the reload snapshot. */
  PropsWithChildren<{ redactFromReload?: boolean }>
> = ({ children, redactFromReload = false }) => {
  const source = useAttachmentSource();
  return (
    <AttachmentBrowserOpenProvider source={source}>
      <AttachmentPreviewBody source={source} redactFromReload={redactFromReload}>
        {isValidElement(children) ? (
          <AttachmentFileContextMenu source={source}>{children}</AttachmentFileContextMenu>
        ) : (
          children
        )}
      </AttachmentPreviewBody>
    </AttachmentBrowserOpenProvider>
  );
};

const AttachmentPreviewBody: FC<PropsWithChildren<{ source: AttachmentSource; redactFromReload: boolean }>> = ({
  children,
  source,
  redactFromReload,
}) => {
  if (source.kind === "image") {
    if (!source.src) return children;
    return redactFromReload ? (
      <ComposerImage source={source} src={source.src}>
        {children}
      </ComposerImage>
    ) : (
      <SentImage source={source} src={source.src}>
        {children}
      </SentImage>
    );
  }

  if (source.kind === "audio") {
    return source.src || source.audio ? (
      <AttachmentAudioDialog source={source} redactFromReload={redactFromReload}>
        {children}
      </AttachmentAudioDialog>
    ) : (
      children
    );
  }

  if (source.kind === "video") {
    return source.src || source.video ? (
      <AttachmentVideoDialog source={source} redactFromReload={redactFromReload}>
        {children}
      </AttachmentVideoDialog>
    ) : (
      children
    );
  }

  if (source.kind === "document") {
    return (
      <AttachmentDocumentDialog source={source} redactFromReload={redactFromReload}>
        {children}
      </AttachmentDocumentDialog>
    );
  }

  if (!(source.file || source.text)) {
    return children;
  }

  const TextDialog = keepsOriginal(source) ? SentTextDialog : AttachmentTextDialog;
  return (
    <TextDialog source={source} redactFromReload={redactFromReload}>
      {children}
    </TextDialog>
  );
};
