// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import "@/i18n/en/surfaces";
// Avatar removed — caused circular crop on image thumbnails
import {
  AttachmentCardPreview,
  attachmentPreview,
} from "@/components/assistant-ui/attachment-card-preview";
import { AttachmentPreviewDialog } from "@/components/assistant-ui/attachment-preview";
import { useLocale, useT } from "@/i18n";
import { longAttachmentTokens } from "@/features/chat/attachment-length";
import { isExternalModelId } from "@/features/chat/external-providers";
import { useChatRuntimeStore } from "@/features/chat/stores/chat-runtime-store";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { TooltipIconButton } from "@/components/assistant-ui/tooltip-icon-button";
import { Button } from "@/components/ui/button";
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card";
import { useAttachmentImageSrc } from "@/components/assistant-ui/use-attachment-source";
import {
  ATTACHMENT_KIND_ICON_CLASS,
  ATTACHMENT_KIND_ICONS,
  attachmentFileKind,
  attachmentKindLabel,
  COMPOSER_ATTACHMENT_MAX_ROWS,
  composerAttachmentsOverflow,
  sentAttachmentLayout,
  type AttachmentFileKind,
  type SentAttachmentLayout,
  type DocumentAnnotations,
  annotationPlace,
  annotationsOfFile,
  createPastedTextFile,
  attachmentFailure,
  isAnnotationsContent,
  isPastedTextContent,
  isPastedTextFile,
  parseAnnotationsContent,
  pastedTextContentBytes,
  pastedTextContentBody,
  pastedTextOf,
  pastedTextOpening,
  pastedTextTitle,
  showPasteInBox,
} from "@/features/chat";
import { formatBytes } from "@/features/hub";
import { useAppearanceCustomStore } from "@/features/settings";
import { ComposerAttachmentByIdProvider } from "@/components/assistant-ui/stale-safe-scopes";
import { cn } from "@/lib/utils";
import { useShallow } from "zustand/shallow";
import {
  AttachmentPrimitive,
  ComposerPrimitive,
  MessagePrimitive,
  useAui,
  useAuiState,
} from "@assistant-ui/react";
import {
  FileEmpty02Icon,
  Comment01Icon,
  InternetIcon,
  TextAlignLeft01Icon,
  PlusSignIcon,
  Cancel01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { MessageCircleIcon } from "@/lib/hugeicons-derived";
import {
  createContext,
  type FC,
  type MouseEvent,
  type ReactNode,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { PdfPasswordForm } from "@/components/file-viewer/pdf-password-form";
import { Spinner } from "@/components/ui/spinner";

export const CARD_SLOT =
  "shrink-0 w-[calc((100%_-_var(--spacing)*6)/4.15)] min-w-[calc(7.5rem*var(--ui-space-scale,1))]";
export const CARD_SIZE = "h-[calc(7rem*var(--ui-space-scale,1))] w-full";
// The Library's thumbnail bounds; an image card keeps the row's height, past these it is cropped.
const MIN_IMAGE_RATIO = 2 / 3;
const MAX_IMAGE_RATIO = 3 / 2;
const SENT_IMAGE_SIZE = "size-[calc(9rem*var(--ui-space-scale,1))]";
const SENT_IMAGE_SIZE_COMPACT = "size-[calc(5rem*var(--ui-space-scale,1))]";
const SENT_ROW_WIDTH = "w-[calc(18rem*var(--ui-space-scale,1))]";
export const CARD_EDGE =
  "border border-[color-mix(in_oklab,var(--foreground)_calc(12%*var(--contrast-edge-gain,1)),transparent)]";
// No fill, so cards take the composer background; hover still tints.
export const CARD_SURFACE =
  "hover:bg-[color-mix(in_oklab,var(--foreground)_6%,transparent)]";

const useAttachmentKind = (): {
  name: string;
  kind: AttachmentFileKind;
} => {
  const name = useAuiState(({ attachment }) => attachment.name ?? "");
  const isImage = useAuiState(({ attachment }) => attachment.type === "image");
  const contentType = useAuiState(
    ({ attachment }) =>
      // An unknown type reads as "", which must not hide the stored one.
      (attachment as { file?: File }).file?.type ||
      (attachment as { contentType?: string }).contentType ||
      "",
  );
  return {
    name,
    kind: isImage ? "image" : attachmentFileKind(name, contentType),
  };
};

const AttachmentKindIcon: FC<{ kind: AttachmentFileKind; className?: string }> = ({
  kind,
  className,
}) => (
  <HugeiconsIcon
    icon={ATTACHMENT_KIND_ICONS[kind]}
    strokeWidth={1.75}
    className={cn("shrink-0", ATTACHMENT_KIND_ICON_CLASS[kind], className)}
  />
);

const CardCenter: FC<{ children?: ReactNode }> = ({ children }) => (
  <span className="flex h-full min-h-0 flex-1 items-center justify-center px-3 text-muted-foreground">
    {children ?? <HugeiconsIcon icon={FileEmpty02Icon} strokeWidth={1.5} className="size-6" />}
  </span>
);

const FileCardBody: FC<{
  name: string;
  kind: AttachmentFileKind;
  center?: ReactNode;
  icon?: ReactNode;
  preview?: ReactNode;
}> = ({ name, kind, center, icon, preview }) => (
  <span className="flex h-full w-full flex-col">
    {preview ? (
      <span className="min-h-0 flex-1 overflow-hidden">{preview}</span>
    ) : (
      <CardCenter>{center}</CardCenter>
    )}
    <span className={cn("flex min-w-0 items-center gap-1.5 px-2.25 pb-[calc(var(--spacing)*1.75-1px)]", preview && "pt-[calc(var(--spacing)*1.75-3px)]")}>
      {icon ?? <AttachmentKindIcon kind={kind} className="size-3.25" />}
      <span className="min-w-0 truncate text-ui-11p5 leading-ui-15 text-foreground">
        {name}
      </span>
    </span>
  </span>
);

const CardImageOrBody: FC<{
  name: string;
  kind: AttachmentFileKind;
  src: string | undefined;
  /** Width over height, once the image has decoded. */
  onRatio?: (ratio: number) => void;
  busy?: boolean;
  failed?: boolean;
}> = ({ name, kind, src, onRatio, busy = false, failed = false }) => {
  const file = useAuiState(({ attachment }) => (attachment as { file?: File }).file);
  if (src) {
    return (
      <img
        src={src}
        alt={name || "Attachment preview"}
        onLoad={(event) => {
          const { naturalWidth, naturalHeight } = event.currentTarget;
          if (naturalWidth > 0 && naturalHeight > 0) onRatio?.(naturalWidth / naturalHeight);
        }}
        className="h-full w-full object-cover object-top"
      />
    );
  }
  const preview = failed ? null : attachmentPreview(file, kind);
  return (
    <FileCardBody
      name={name}
      kind={kind}
      icon={busy ? <Spinner className="size-3.25 shrink-0 text-muted-foreground" /> : undefined}
      preview={
        file && preview ? (
          <AttachmentCardPreview file={file} preview={preview} fallback={<CardCenter />} />
        ) : undefined
      }
    />
  );
};

type PastedTextAttachment = {
  readonly file?: File;
  readonly sentText?: string;
  readonly sentBytes?: number;
};

// The text can be megabytes, so the selector only passes references and nothing here copies or scans it.
const usePastedTextAttachment = (): PastedTextAttachment | null => {
  return useAuiState(
    useShallow(({ attachment }): PastedTextAttachment | null => {
      if (attachment.type !== "document") return null;
      const file = (attachment as { file?: File }).file;
      const sentText = attachment.content?.flatMap((part) =>
        part.type === "text" ? [part.text] : [],
      )[0];
      const pasted = file
        ? isPastedTextFile(file)
        : isPastedTextContent(sentText);
      if (!pasted) return null;
      return { file, sentText, sentBytes: pastedTextContentBytes(sentText) };
    }),
  );
};

const useAnnotationsAttachment = (): DocumentAnnotations | null => {
  const { file, sentText } = useAuiState(
    useShallow(({ attachment }) => {
      if (attachment.type !== "document") return { file: undefined, sentText: undefined };
      const file = (attachment as { file?: File }).file;
      const text = attachment.content?.flatMap((part) => (part.type === "text" ? [part.text] : []))[0];
      return { file, sentText: isAnnotationsContent(text) ? text : undefined };
    }),
  );
  return useMemo(() => annotationsOfFile(file) ?? parseAnnotationsContent(sentText), [file, sentText]);
};

const AnnotationsAttachmentUI: FC<{ annotations: DocumentAnnotations; isComposer: boolean }> = ({
  annotations,
  isComposer,
}) => {
  const t = useT();
  const count = annotations.items.length;
  const label = count === 1 ? t("browser.annotate.countOne") : t("browser.annotate.countMany", { count });
  const kind = attachmentFileKind(annotations.file, undefined);
  return (
    <AttachmentPrimitive.Root className="aui-attachment-root group/attachment-card relative">
      <HoverCard openDelay={120} closeDelay={80}>
        <HoverCardTrigger asChild={true}>
          <button
            type="button"
            aria-label={`${label}: ${annotations.file}`}
            className={cn(
              "aui-annotations-chip inline-flex h-9 cursor-default items-center gap-1.5 rounded-full px-3.5 text-sm transition-colors",
              CARD_EDGE,
              "hover:bg-[color-mix(in_oklab,var(--foreground)_calc(5%*var(--contrast-wash-gain,1)),transparent)]",
              isComposer && "pr-7",
            )}
          >
            <HugeiconsIcon icon={Comment01Icon} strokeWidth={1.75} className="size-4 text-muted-foreground" />
            {label}
          </button>
        </HoverCardTrigger>
        <HoverCardContent
          side="top"
          align="start"
          className="w-[min(26rem,calc(100vw-2rem))] rounded-xl p-0 shadow-[0_2px_8px_-2px_rgba(0,0,0,0.16)] ring-0 dark:shadow-[0_8px_28px_-6px_var(--background)]"
        >
          <div className="flex max-h-80 flex-col divide-y divide-border/60 overflow-y-auto">
            {annotations.items.map((item, index) => (
              // biome-ignore lint/suspicious/noArrayIndexKey: the list is fixed once sent
              <div key={index} className="flex min-w-0 flex-col gap-1.5 px-4 py-3">
                <span className="flex min-w-0 items-center gap-2 text-ui-13 text-primary">
                  {annotations.url ? (
                    <HugeiconsIcon icon={InternetIcon} strokeWidth={1.75} className="size-4 text-muted-foreground" />
                  ) : annotations.chat ? (
                    <HugeiconsIcon icon={MessageCircleIcon} strokeWidth={1.75} className="size-4 text-muted-foreground" />
                  ) : (
                    <AttachmentKindIcon kind={kind} className={cn("size-4", ATTACHMENT_KIND_ICON_CLASS[kind])} />
                  )}
                  <span className="truncate" title={annotations.url}>
                    {annotations.file}
                  </span>
                </span>
                <span className="truncate text-ui-13 text-muted-foreground">
                  {[annotationPlace(item.location, t), item.quote].filter(Boolean).join(": ")}
                </span>
                {/* Add to chat may leave a passage without a comment. */}
                {item.request ? (
                  <span className="whitespace-pre-wrap break-words text-ui-14 text-foreground">{item.request}</span>
                ) : null}
              </div>
            ))}
          </div>
        </HoverCardContent>
      </HoverCard>
      {isComposer && <AttachmentCardRemove />}
    </AttachmentPrimitive.Root>
  );
};

type PastedTextVariant = "card" | "row" | "pill";

const PastedTextIcon: FC<{ className: string }> = ({ className }) => (
  <HugeiconsIcon
    icon={TextAlignLeft01Icon}
    strokeWidth={2}
    className={cn("shrink-0 text-muted-foreground", className)}
  />
);

const ShowInTextField: FC<{ attachment: PastedTextAttachment }> = ({ attachment }) => {
  const t = useT();
  const aui = useAui();
  const show = (event: MouseEvent<HTMLButtonElement>) => {
    const { file, sentText } = attachment;
    const text = pastedTextOf(file) ?? pastedTextContentBody(sentText ?? "");
    const input = event.currentTarget.form?.querySelector("textarea");
    if (!input || text.length === 0) return;
    const composer = aui.composer();
    const card = file ?? createPastedTextFile(text);
    const attached = () => composer.getState().attachments.find((item: { file?: File }) => item.file === card);
    void aui.attachment().remove();
    showPasteInBox(input, text, (next) => composer.setText(next), {
      attached: () => attached() !== undefined,
      restore: () => void composer.addAttachment(card).catch(() => undefined),
      remove: () => {
        const shown = attached();
        if (shown) void composer.attachment({ id: shown.id }).remove();
      },
    });
  };
  const label = t("chatComposer.attachment.showInTextField");
  return (
    <button
      type="button"
      title={label}
      onClick={show}
      className="flex max-w-full items-center self-start rounded-sm text-ui-11 font-semibold leading-ui-15 text-muted-foreground transition-colors hover:text-foreground focus-visible:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none"
    >
      <span className="truncate underline underline-offset-2">{label}</span>
      <HugeiconsIcon icon={ChevronRightStandardIcon} strokeWidth={2.5} className="ml-px size-2.5 shrink-0" />
    </button>
  );
};

const PastedTextAttachmentUI: FC<{
  attachment: PastedTextAttachment;
  isComposer: boolean;
  variant: PastedTextVariant;
}> = ({ attachment, isComposer, variant }) => {
  const t = useT();
  const { file, sentText } = attachment;
  const longNote = useLongFileNote();
  const opening = useMemo(() => pastedTextOpening(file, sentText), [file, sentText]);
  const title = pastedTextTitle(opening) || t("chatComposer.attachment.pasted");
  const bytes = file?.size ?? attachment.sentBytes;
  const sizeLabel = bytes === undefined ? t("chatComposer.attachment.pasted") : formatBytes(bytes);
  const label = { title, "aria-label": `${t("chatComposer.attachment.pasted")}: ${title}` };
  const chip =
    variant === "card" ? (
      <button
        className={cn(
          "aui-pasted-text-card flex cursor-pointer overflow-hidden rounded-[14px] text-left transition-colors",
          CARD_SIZE,
          CARD_EDGE,
          CARD_SURFACE,
        )}
        type="button"
        aria-label={label["aria-label"]}
      >
        <span
          className={cn(
            "mx-2.5 mt-2.5 min-w-0 flex-1 overflow-hidden whitespace-pre-wrap break-words text-ui-11 leading-ui-15 text-foreground [mask-image:linear-gradient(to_bottom,black_45%,transparent)]",
            longNote ? "mb-11" : "mb-7",
          )}
        >
          {opening.slice(0, 500).trimStart().replace(/\n\s*\n/g, "\n")}
        </span>
      </button>
    ) : variant === "row" ? (
      <button
        className={cn(
          "aui-pasted-text-row flex max-w-full cursor-pointer items-center gap-3 rounded-[14px] px-4 py-3 text-left transition-colors",
          SENT_ROW_WIDTH,
          CARD_EDGE,
          "hover:bg-[color-mix(in_oklab,var(--foreground)_5%,transparent)]",
        )}
        type="button"
        {...label}
      >
        <PastedTextIcon className="size-7" />
        <span className="flex min-w-0 flex-col">
          <span className="truncate font-medium text-sm">{title}</span>
          <span className="truncate text-muted-foreground text-xs">
            {sizeLabel}
          </span>
        </span>
      </button>
    ) : (
      <button
        className={cn(
          "aui-pasted-text-pill inline-flex h-9 max-w-[calc(16rem*var(--ui-space-scale,1))] cursor-pointer items-center gap-1.5 rounded-full px-3 text-sm transition-colors",
          CARD_EDGE,
          "hover:bg-[color-mix(in_oklab,var(--foreground)_5%,transparent)]",
        )}
        type="button"
        {...label}
      >
        <PastedTextIcon className="size-4" />
        <span className="truncate">{title}</span>
      </button>
    );

  return (
    <AttachmentPrimitive.Root
      className={cn(
        "aui-attachment-root relative",
        variant === "card" && cn("group/attachment-card", CARD_SLOT),
      )}
    >
      <AttachmentPreviewDialog redactFromReload={isComposer}>{chip}</AttachmentPreviewDialog>
      {variant === "card" ? (
        <div className="absolute right-1 bottom-2 left-[calc(var(--spacing)*2.5+1px)] flex flex-col">
          {longNote ? (
            <span
              title={longNote}
              className="truncate text-ui-10 leading-ui-15 text-amber-700 dark:text-amber-300"
            >
              {longNote}
            </span>
          ) : null}
          <ShowInTextField attachment={attachment} />
        </div>
      ) : null}
      {isComposer && <AttachmentCardRemove />}
    </AttachmentPrimitive.Root>
  );
};

const AttachmentCardRemove: FC = () => {
  const t = useT();
  return (
    <AttachmentPrimitive.Remove asChild={true}>
      <Button
        variant="ghost"
        size="icon"
        aria-label={t("chatComposer.removeAttachment")}
        className="aui-attachment-card-remove absolute top-1.5 right-1.5 size-5 rounded-full bg-white p-0 opacity-0 shadow-sm ring-1 ring-black/15 transition-opacity hover:bg-white! dark:bg-black dark:ring-white/20 dark:hover:bg-black! focus-visible:opacity-100 group-hover/attachment-card:opacity-100 group-focus-within/attachment-card:opacity-100 [@media(pointer:coarse)]:opacity-100 [&_svg]:text-black dark:[&_svg]:text-white"
      >
        <HugeiconsIcon icon={Cancel01Icon} className="aui-attachment-remove-icon size-3 stroke-[2.5px]" />
      </Button>
    </AttachmentPrimitive.Remove>
  );
};

const READING_DELAY_MS = 250;

function useReadingFile(): boolean {
  const reading = useAuiState(({ attachment }) => attachment.status.type === "running");
  const [shown, setShown] = useState(false);
  useEffect(() => {
    if (!reading) return;
    const timer = setTimeout(() => setShown(true), READING_DELAY_MS);
    return () => {
      clearTimeout(timer);
      setShown(false);
    };
  }, [reading]);
  return reading && shown;
}

const FailedFile: FC = () => {
  const t = useT();
  const aui = useAui();
  const file = useAuiState(({ attachment }) => (attachment as { file?: File }).file);
  const failure = useAuiState(({ attachment }) => attachmentFailure(attachment));
  if (!failure) return null;
  const readAgain = async () => {
    if (!file) return;
    const composer = aui.composer();
    await aui.attachment().remove();
    await composer.addAttachment(file).catch(() => undefined);
  };
  return (
    <div className="pointer-events-none absolute inset-x-px top-px bottom-7.5 flex flex-col items-center justify-center gap-1.5 rounded-t-[13px] bg-background px-2 text-center text-ui-11 leading-tight text-muted-foreground">
      {failure.password && file ? (
        <PdfPasswordForm
          file={file}
          wrong={failure.password === "wrong"}
          onSubmit={() => void readAgain()}
          compact={true}
          className="pointer-events-auto"
        />
      ) : (
        <>
          <span title={failure.message || undefined}>{t("chatComposer.attachment.failed")}</span>
          {file ? (
            <button
              type="button"
              onClick={() => void readAgain()}
              className="pointer-events-auto rounded-sm text-foreground underline underline-offset-2 outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              {t("chatComposer.attachment.retry")}
            </button>
          ) : null}
        </>
      )}
    </div>
  );
};

function useLongFileNote(): string | null {
  const t = useT();
  const locale = useLocale();
  const file = useAuiState(({ attachment }) => (attachment as { file?: File }).file);
  const limit = useChatRuntimeStore((s) =>
    s.params.checkpoint && !isExternalModelId(s.params.checkpoint) ? s.loadedContextLength : null,
  );
  const waiting = useAuiState(({ attachment }) => attachment.status.type === "requires-action");
  const tokens = waiting ? longAttachmentTokens(file, limit) : null;
  if (tokens === null) return null;
  const short = (count: number) =>
    new Intl.NumberFormat(locale, { notation: "compact", maximumFractionDigits: 0 }).format(count);
  return limit !== null && tokens > limit
    ? t("chatComposer.attachment.longerThanModel", { limit: short(limit) })
    : t("chatComposer.attachment.long", { tokens: short(tokens) });
}

const LongFile: FC = () => {
  const note = useLongFileNote();
  return note === null ? null : (
    <p
      title={note}
      className="absolute inset-x-px bottom-6 bg-amber-100 px-2 py-1 text-center text-ui-11 leading-tight text-amber-900 dark:bg-amber-950 dark:text-amber-200"
    >
      {note}
    </p>
  );
};

const ComposerAttachmentCard: FC = () => {
  const t = useT();
  const reading = useReadingFile();
  const failed = useAuiState(({ attachment }) => attachmentFailure(attachment) !== null);
  const pastedText = usePastedTextAttachment();
  const annotations = useAnnotationsAttachment();
  const src = useAttachmentImageSrc();
  const attachmentId = useAuiState(({ attachment }) => attachment.id);
  const { name, kind } = useAttachmentKind();
  const [ratio, setRatio] = useState<number | null>(null);

  if (annotations) {
    return (
      <div className={cn("flex items-end", CARD_SLOT)}>
        <AnnotationsAttachmentUI key={attachmentId} annotations={annotations} isComposer={true} />
      </div>
    );
  }

  if (pastedText) {
    return (
      <PastedTextAttachmentUI
        key={attachmentId}
        attachment={pastedText}
        isComposer={true}
        variant="card"
      />
    );
  }

  const label = attachmentKindLabel(kind, name);
  return (
    <AttachmentPrimitive.Root
      key={attachmentId}
      className={cn(
        "aui-attachment-root aui-attachment-card group/attachment-card relative",
        src ? "shrink-0" : CARD_SLOT,
      )}
      style={
        src
          ? {
              width: `calc(7rem * var(--ui-space-scale, 1) * ${Math.min(Math.max(ratio ?? 1, MIN_IMAGE_RATIO), MAX_IMAGE_RATIO)})`,
            }
          : undefined
      }
    >
      <AttachmentPreviewDialog redactFromReload={true}>
        <button
          className={cn(
            "aui-attachment-card-tile flex cursor-pointer overflow-hidden rounded-[14px] text-left transition-colors",
            CARD_SIZE,
            CARD_EDGE,
            !src && CARD_SURFACE,
          )}
          type="button"
          title={name}
          aria-label={name ? `${label} attachment: ${name}` : `${label} attachment`}
          aria-busy={reading}
        >
          <CardImageOrBody name={name} kind={kind} src={src} onRatio={setRatio} busy={reading} failed={failed} />
        </button>
      </AttachmentPreviewDialog>
      {failed ? <FailedFile /> : <LongFile />}
      <span role="status" className="sr-only">
        {reading ? `${name}: ${t("chatComposer.attachment.reading")}` : ""}
      </span>
      <AttachmentCardRemove />
    </AttachmentPrimitive.Root>
  );
};

const SentAttachmentLayoutContext = createContext<SentAttachmentLayout>("list");

const NoAttachment: FC = () => null;

const SentImageTile: FC = () => {
  const layout = useContext(SentAttachmentLayoutContext);
  const attachmentId = useAuiState(({ attachment }) => attachment.id);
  const { name, kind } = useAttachmentKind();
  return (
    <AttachmentPrimitive.Root key={attachmentId} className="aui-attachment-root relative">
      <AttachmentPreviewDialog redactFromReload={false}>
        <button
          className={cn(
            "aui-attachment-image-tile block cursor-pointer overflow-hidden rounded-[14px] transition-opacity hover:opacity-85",
            layout === "list" ? SENT_IMAGE_SIZE : SENT_IMAGE_SIZE_COMPACT,
            CARD_EDGE,
          )}
          type="button"
          title={name}
          aria-label={name ? `Image attachment: ${name}` : "Image attachment"}
        >
          <SentImageThumb name={name} kind={kind} />
        </button>
      </AttachmentPreviewDialog>
    </AttachmentPrimitive.Root>
  );
};

const SentImageThumb: FC<{ name: string; kind: AttachmentFileKind }> = ({
  name,
  kind,
}) => {
  const src = useAttachmentImageSrc();
  if (src) {
    return (
      <img
        src={src}
        alt={name || "Attachment preview"}
        className="h-full w-full object-cover"
      />
    );
  }
  return (
    <span className="flex h-full w-full items-center justify-center bg-muted">
      <AttachmentKindIcon kind={kind} className="size-6" />
    </span>
  );
};

const SentFileItem: FC = () => {
  const layout = useContext(SentAttachmentLayoutContext);
  const pastedText = usePastedTextAttachment();
  const annotations = useAnnotationsAttachment();
  const attachmentId = useAuiState(({ attachment }) => attachment.id);
  const { name, kind } = useAttachmentKind();

  if (annotations) {
    return <AnnotationsAttachmentUI key={attachmentId} annotations={annotations} isComposer={false} />;
  }

  if (pastedText) {
    return (
      <PastedTextAttachmentUI
        key={attachmentId}
        attachment={pastedText}
        isComposer={false}
        variant={layout === "list" ? "row" : "pill"}
      />
    );
  }

  const label = attachmentKindLabel(kind, name);
  const accessibleName = name ? `${label} attachment: ${name}` : `${label} attachment`;
  return (
    <AttachmentPrimitive.Root
      key={attachmentId}
      className="aui-attachment-root relative max-w-full"
    >
      <AttachmentPreviewDialog redactFromReload={false}>
        {layout === "list" ? (
          <button
            className={cn(
              "aui-attachment-row flex max-w-full cursor-pointer items-center gap-3 rounded-[14px] px-4 py-3 text-left transition-colors",
              SENT_ROW_WIDTH,
              CARD_EDGE,
              "hover:bg-[color-mix(in_oklab,var(--foreground)_5%,transparent)]",
            )}
            type="button"
            title={name}
            aria-label={accessibleName}
          >
            <AttachmentKindIcon kind={kind} className="size-7" />
            <span className="flex min-w-0 flex-col">
              <span className="truncate font-medium text-sm">
                {name || label}
              </span>
              <span className="truncate text-muted-foreground text-xs">
                {label}
              </span>
            </span>
          </button>
        ) : (
          <button
            className={cn(
              "aui-attachment-chip inline-flex h-9 max-w-[calc(16rem*var(--ui-space-scale,1))] cursor-pointer items-center gap-1.5 rounded-full px-3 text-sm transition-colors",
              CARD_EDGE,
              "hover:bg-[color-mix(in_oklab,var(--foreground)_5%,transparent)]",
            )}
            type="button"
            title={name}
            aria-label={accessibleName}
          >
            <AttachmentKindIcon kind={kind} className="size-4" />
            <span className="truncate">{name || label}</span>
          </button>
        )}
      </AttachmentPreviewDialog>
    </AttachmentPrimitive.Root>
  );
};

// Module constants: the primitive re-renders every attachment when these change identity.
const SENT_IMAGE_COMPONENTS = {
  Image: SentImageTile,
  Document: NoAttachment,
  File: NoAttachment,
};
const SENT_FILE_COMPONENTS = {
  Image: NoAttachment,
  Document: SentFileItem,
  File: SentFileItem,
};
/** A sent message's side: the user's bubble sits at the end, a character chat's persona line at the start. */
export type SentMessageAlign = "start" | "end";
export const SENT_ALIGN_CLASSES: Record<SentMessageAlign, { items: string; justify: string }> = {
  start: { items: "items-start", justify: "justify-start" },
  end: { items: "items-end", justify: "justify-end" },
};

export const UserMessageAttachments: FC<{ align?: SentMessageAlign }> = ({ align = "end" }) => {
  const setting = useAppearanceCustomStore(
    (s) => s.customization.sentAttachments,
  );
  const count = useAuiState(({ message }) =>
    message.role === "user" ? message.attachments.length : 0,
  );
  if (count === 0) return null;
  const layout = sentAttachmentLayout(setting, count);
  const { items, justify } = SENT_ALIGN_CLASSES[align];
  return (
    <SentAttachmentLayoutContext.Provider value={layout}>
      <div className={cn("aui-user-message-attachments-end flex w-full flex-col gap-2", items)}>
        <div className={cn("aui-user-message-attachment-images flex max-w-full flex-row flex-wrap gap-2 empty:hidden", justify)}>
          <MessagePrimitive.Attachments components={SENT_IMAGE_COMPONENTS} />
        </div>
        <div
          className={cn(
            "aui-user-message-attachment-files max-w-full empty:hidden",
            layout === "list"
              ? cn("flex flex-col gap-2", items)
              : cn("flex flex-row flex-wrap gap-2", justify),
          )}
        >
          <MessagePrimitive.Attachments components={SENT_FILE_COMPONENTS} />
        </div>
      </div>
    </SentAttachmentLayoutContext.Provider>
  );
};

// The layout decision is a DOM data attribute, never state, so a resize or new card re-renders no card.
export const ComposerAttachments: FC<{
  className?: string;
  /** One scrolling row once the thread has messages, so the strip does not push the reply up. */
  oneRowInChat?: boolean;
}> = ({ className, oneRowInChat = false }) => {
  const count = useAuiState(({ composer }) => composer.attachments.length);
  const inChat = useAuiState(({ thread }) => !thread.isEmpty);
  const maxRows = oneRowInChat && inChat ? 1 : COMPOSER_ATTACHMENT_MAX_ROWS;
  const ref = useRef<HTMLDivElement | null>(null);
  const previousCount = useRef(count);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const layout = () => {
      const style = getComputedStyle(el);
      const width =
        el.clientWidth -
        Number.parseFloat(style.paddingLeft) -
        Number.parseFloat(style.paddingRight);
      const strip = composerAttachmentsOverflow(
        [...el.children].map((card) => card.getBoundingClientRect().width),
        width,
        Number.parseFloat(style.columnGap) || 0,
        maxRows,
      );
      const next = strip ? "strip" : "wrap";
      if (el.dataset.layout !== next) el.dataset.layout = next;
    };
    layout();
    if (count > previousCount.current && el.dataset.layout === "strip") {
      el.scrollLeft = el.scrollWidth;
    }
    previousCount.current = count;
    // An image card widens to its proportions once it decodes, without resizing the row.
    const observer = new ResizeObserver(layout);
    observer.observe(el);
    for (const card of el.children) observer.observe(card);
    const onWheel = (event: WheelEvent) => {
      if (el.dataset.layout !== "strip") return;
      if (Math.abs(event.deltaY) <= Math.abs(event.deltaX)) return;
      const max = el.scrollWidth - el.clientWidth;
      const next = Math.min(max, Math.max(0, el.scrollLeft + event.deltaY));
      if (next === el.scrollLeft) return;
      event.preventDefault();
      el.scrollLeft = next;
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      observer.disconnect();
      el.removeEventListener("wheel", onWheel);
    };
  }, [count, maxRows]);

  return (
    <div
      ref={ref}
      data-reload-snapshot-sensitive
      className={cn(
        "aui-composer-attachments aui-composer-attachment-cards mb-[calc(0.5rem*var(--ui-space-scale,1))] flex w-full flex-row flex-wrap gap-2 px-1.5 pt-0.5 pb-1 empty:hidden data-[layout=strip]:flex-nowrap data-[layout=strip]:overflow-x-auto data-[layout=strip]:overscroll-x-contain",
        className,
      )}
    >
      <ComposerAttachmentCardList />
    </div>
  );
};

// Not ComposerPrimitive.Attachments: its index keys remount every card after a removal.
const ComposerAttachmentCardList: FC = () => {
  const ids = useAuiState(
    useShallow(({ composer }) =>
      composer.attachments.map((attachment) => attachment.id),
    ),
  );
  return ids.map((id) => (
    <ComposerAttachmentByIdProvider key={id} id={id}>
      <ComposerAttachmentCard />
    </ComposerAttachmentByIdProvider>
  ));
};

export const ComposerAddAttachment: FC = () => {
  return (
    <ComposerPrimitive.AddAttachment asChild={true}>
      <TooltipIconButton
        tooltip="Add Attachment"
        side="bottom"
        variant="ghost"
        size="icon"
        className="aui-composer-add-attachment size-8.5 rounded-full p-1 font-semibold text-xs hover:bg-muted-foreground/15 dark:hover:bg-muted-foreground/30"
        aria-label="Add Attachment"
      >
        <HugeiconsIcon icon={PlusSignIcon} className="aui-attachment-add-icon size-5 stroke-[1.5px]" />
      </TooltipIconButton>
    </ComposerPrimitive.AddAttachment>
  );
};

export { AttachmentKindIcon, FileCardBody };
