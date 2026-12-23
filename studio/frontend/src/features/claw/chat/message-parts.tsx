// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAuiState } from "@assistant-ui/react";
import {
  Alert02Icon,
  Attachment01Icon,
  Clock01Icon,
  Download04Icon,
  FavouriteIcon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { ChevronDownStandardIcon } from "@/lib/chevron-icons";
import { TestTubeOutlineIcon } from "@/lib/hugeicons-derived";
import { type FC, type ReactNode, useEffect, useState } from "react";
import { AudioPlayer } from "@/components/assistant-ui/audio-player";
import { openImageViewer, useImageViewerStore } from "@/components/image-viewer";
import { authFetch } from "@/features/auth";
import { useLocale, useT } from "@/i18n";
import { useTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { TelegramLogo } from "../telegram-logo";
import { clawSentFileUrl, clawWorkspaceFileUrl } from "../api";
import { useClawBubbles, useInClawThread } from "../claw-thread-context";
import { jobTitle } from "../jobs/job-name";
import { deliveryOf, shownBefore } from "./job-notice";
import { downloadClawFile, openClawFile, sizeLabel } from "../file-download";
import { useClawStore } from "../store";
import { clawTime } from "../time-zone";
import type { ClawFileView } from "../types";

interface ClawMeta {
  channel?: string;
  files?: ClawFileView[];
  delivery?: { kind?: string; job?: string; jobKind?: string; at?: number; telegram?: boolean };
  brief?: string;
  job?: string;
}

function useClawMeta(): ClawMeta | null {
  const inClaw = useInClawThread();
  const meta = useAuiState(({ message }) => {
    const custom = (message.metadata as { custom?: Record<string, unknown> } | undefined)?.custom;
    return (custom?.claw as ClawMeta | undefined) ?? null;
  });
  return inClaw ? meta : null;
}

async function fetchClawFile(url: string): Promise<Blob> {
  const response = await authFetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.blob();
}

/** An <img> cannot send the session's credentials. Undefined while it loads, null if it can't be read. */
function useClawFileUrl(url: string, read?: ClawGallery["read"]): string | null | undefined {
  const [objectUrl, setObjectUrl] = useState<string | null>();
  useEffect(() => {
    let revoked = false;
    let made: string | null = null;
    const settle = (blob: Blob | null) => {
      if (revoked) return;
      made = blob && URL.createObjectURL(blob);
      read?.set(url, blob);
      setObjectUrl(made);
    };
    fetchClawFile(url).then(settle, () => settle(null));
    return () => {
      revoked = true;
      if (made) URL.revokeObjectURL(made);
    };
  }, [url, read]);
  return objectUrl;
}

export const ClawChannelBadge: FC = () => {
  const t = useT();
  const meta = useClawMeta();
  if (meta?.channel !== "telegram") return null;
  return (
    <span
      className="flex size-6 shrink-0 items-center justify-center rounded-full text-[#229ED9]"
      title={t("claw.message.fromTelegram")}
      aria-label={t("claw.message.fromTelegram")}
      data-claw-channel="telegram"
    >
      <TelegramLogo />
    </span>
  );
};

const FileChip: FC<{ name: string; detail: string; url: string; mime?: string }> = ({ name, detail, url, mime }) => {
  const t = useT();
  return (
    <div className="flex max-w-64 items-center self-start rounded-md border border-border/70 bg-background text-ui-13 transition-colors hover:bg-muted">
    <button
      type="button"
      onClick={() => void openClawFile(url, name, mime)}
      title={t("claw.message.open", { name })}
      className="flex min-w-0 flex-1 cursor-pointer items-center gap-2 py-2 pl-3 text-left"
      data-claw-open-file=""
    >
      <HugeiconsIcon icon={Attachment01Icon} strokeWidth={1.75} className="size-4 shrink-0 text-muted-foreground" />
      <span className="min-w-0 flex-1">
        <span className="block truncate font-medium">{name}</span>
        {detail ? <span className="block truncate text-muted-foreground">{detail}</span> : null}
      </span>
    </button>
    <button
      type="button"
      onClick={() => void downloadClawFile(url, name)}
      aria-label={t("claw.message.download", { name })}
      title={t("claw.message.download", { name })}
      className="mx-1.5 flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:text-foreground"
    >
      <HugeiconsIcon icon={Download04Icon} strokeWidth={1.75} className="size-4" />
    </button>
    </div>
  );
};

interface ClawImage {
  url: string;
  name: string;
  caption?: string;
}

/** One message's images in order, with the bytes its tiles have read so far (null: unreadable). */
interface ClawGallery {
  images: ClawImage[];
  read: Map<string, Blob | null>;
}

function useClawGallery(images: ClawImage[]): ClawGallery {
  const [read] = useState(() => new Map<string, Blob | null>());
  return { images, read };
}

function viewClawImage({ images, read }: ClawGallery, url: string, opener: HTMLElement): void {
  const shown = images.filter((image) => read.get(image.url) !== null);
  openImageViewer(
    shown.map((image) => ({
      key: image.url,
      title: image.caption || image.name,
      fileName: image.name,
      // The bytes, not the tile's URL: that is revoked when the message unmounts.
      load: async () => read.get(image.url) ?? fetchClawFile(image.url),
    })),
    shown.findIndex((image) => image.url === url),
  );
  // The viewer has no trigger to give the focus back to. The page stays hidden from screen readers until it is gone.
  const giveBack = () => {
    if (!opener.isConnected) return;
    if (opener.closest("[aria-hidden=true]")) requestAnimationFrame(giveBack);
    else opener.focus({ preventScroll: true });
  };
  const stop = useImageViewerStore.subscribe(({ open }) => {
    if (open) return;
    stop();
    requestAnimationFrame(giveBack);
  });
}

const ImageTile: FC<{ image: ClawImage; gallery: ClawGallery; align: "start" | "end" }> = ({
  image,
  gallery,
  align,
}) => {
  const t = useT();
  const { url, name, caption } = image;
  const src = useClawFileUrl(url, gallery.read);
  const [broken, setBroken] = useState(false);
  if (src === null || broken) return <FileChip name={name} detail={t("imageViewer.failed")} url={url} />;
  return (
    <figure className={cn("flex max-w-72 flex-col gap-1", align === "end" ? "items-end" : "items-start")}>
      {src ? (
        <button
          type="button"
          onClick={(event) => viewClawImage(gallery, url, event.currentTarget)}
          aria-label={t("library.viewer.openImageNamed", { prompt: caption || name })}
          className="block cursor-zoom-in rounded-xl focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <img
            src={src}
            alt={caption || name}
            onError={() => {
              gallery.read.set(url, null);
              setBroken(true);
            }}
            className="max-h-64 max-w-72 rounded-xl border border-border/60 object-cover"
          />
        </button>
      ) : (
        <div className="h-32 w-48 animate-pulse rounded-xl bg-muted" />
      )}
      {caption ? <figcaption className="text-ui-13 text-muted-foreground">{caption}</figcaption> : null}
    </figure>
  );
};

const AudioTile: FC<{ url: string; name: string; detail: string; align: "start" | "end" }> = ({
  url,
  name,
  detail,
  align,
}) => {
  const src = useClawFileUrl(url);
  return (
    <figure className={cn("flex w-72 max-w-full flex-col gap-1", align === "end" ? "text-right" : "text-left")}>
      {src ? (
        <AudioPlayer src={src} filename={name} className="my-0" />
      ) : (
        <div className="h-14 animate-pulse rounded-lg bg-muted" />
      )}
      <figcaption className="text-ui-13">
        <span className="block truncate font-medium">{name}</span>
        {detail ? <span className="block truncate text-muted-foreground">{detail}</span> : null}
      </figcaption>
    </figure>
  );
};

const isAudio = (file: ClawFileView): boolean => (file.mime ?? "").startsWith("audio/");

const ownerImage = (file: ClawFileView): ClawImage | null =>
  file.path && file.kind === "image"
    ? { url: clawWorkspaceFileUrl(file.path), name: file.name }
    : null;

const sentImage = (file: ClawFileView): ClawImage | null =>
  file.id && (file.mime ?? "").startsWith("image/")
    ? { url: clawSentFileUrl(file.id, file.name), name: file.name, caption: file.caption }
    : null;

const imagesOf = (files: ClawFileView[], imageOf: (file: ClawFileView) => ClawImage | null): ClawImage[] =>
  files.map(imageOf).filter((image) => image !== null);

export const ClawMessageFiles: FC = () => {
  const meta = useClawMeta();
  const files = meta?.files ?? [];
  const gallery = useClawGallery(imagesOf(files, ownerImage));
  if (files.length === 0) return null;
  return (
    <div className="flex flex-wrap justify-end gap-2" data-claw-files="sent-by-owner">
      {files.map((file) => {
        if (!file.path) return null;
        const url = clawWorkspaceFileUrl(file.path);
        if (isAudio(file)) {
          return <AudioTile key={file.path} url={url} name={file.name} detail={sizeLabel(file.bytes)} align="end" />;
        }
        const image = ownerImage(file);
        return image ? (
          <ImageTile key={file.path} image={image} gallery={gallery} align="end" />
        ) : (
          <FileChip key={file.path} name={file.name} detail={sizeLabel(file.bytes)} url={url} mime={file.mime} />
        );
      })}
    </div>
  );
};

export const ClawSentFiles: FC = () => {
  const meta = useClawMeta();
  const files = (meta?.files ?? []).filter((file) => file.id);
  const gallery = useClawGallery(imagesOf(files, sentImage));
  if (files.length === 0) return null;
  return (
    <div className="mt-2 flex flex-wrap gap-2" data-claw-files="sent-by-claw">
      {files.map((file) => {
        const url = clawSentFileUrl(file.id as string, file.name);
        const detail = [file.caption, sizeLabel(file.size)].filter(Boolean).join(" · ");
        if (isAudio(file)) {
          return <AudioTile key={file.id} url={url} name={file.name} detail={detail} align="start" />;
        }
        const image = sentImage(file);
        return image ? (
          <ImageTile key={file.id} image={image} gallery={gallery} align="start" />
        ) : (
          <FileChip key={file.id} name={file.name} detail={detail} url={url} mime={file.mime} />
        );
      })}
    </div>
  );
};

const DELIVERY_ICONS: Record<string, IconSvgElement> = {
  heartbeat: FavouriteIcon,
  training: TestTubeOutlineIcon,
  research: Telescope02Icon,
};

export const ClawDeliveryHeader: FC = () => {
  const t = useT();
  const locale = useLocale();
  useTimeFormat();
  const meta = useClawMeta();
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  const delivery = meta?.delivery;
  const bubbles = useClawBubbles();
  const repeated = useAuiState(
    ({ thread, message }) =>
      bubbles && Boolean(delivery?.job) && deliveryOf(shownBefore(thread.messages, message.index))?.job === delivery?.job,
  );
  if (!delivery || repeated) return null;
  const time = typeof delivery.at === "number" ? clawTime(delivery.at, zone, locale) : "";
  const alert = delivery.kind === "alert";
  const source = delivery.jobKind;
  const who =
    source === "heartbeat" || source === "training" || source === "research"
      ? t(`claw.delivery.${source}`)
      : bubbles
        ? jobTitle(delivery.job ?? "")
        : t("claw.delivery.job", { name: delivery.job ?? "" });
  return (
    <div
      className={cn(
        "mb-1.5 flex flex-wrap items-center gap-x-1.5 gap-y-0.5 text-ui-12 [&>span]:whitespace-nowrap",
        alert ? "text-amber-700 dark:text-amber-400" : "text-muted-foreground",
      )}
      data-claw-delivery={delivery.kind ?? "finding"}
    >
      <HugeiconsIcon
        icon={alert ? Alert02Icon : (DELIVERY_ICONS[source ?? ""] ?? Clock01Icon)}
        strokeWidth={1.75}
        className="size-3.5"
      />
      <span className="font-medium">{who}</span>
      {time ? <span className="opacity-80" data-claw-delivery-time="">· {time}</span> : null}
      {delivery.telegram ? (
        <span
          className="flex items-center opacity-80"
          title={t("claw.delivery.alsoTelegram")}
          aria-label={t("claw.delivery.alsoTelegram")}
        >
          <TelegramLogo className="size-3.5" />
        </span>
      ) : null}
    </div>
  );
};

export const ClawUserBubble: FC<{ children: ReactNode }> = ({ children }) => {
  const t = useT();
  const meta = useClawMeta();
  if (!meta?.brief) return <>{children}</>;
  const heartbeat = meta.brief === "heartbeat";
  return (
    <details className="group/brief flex w-full max-w-[80%] flex-col items-end" data-claw-brief="">
      <summary className="ml-auto flex w-fit cursor-pointer list-none items-center gap-1.5 rounded-full bg-muted/60 px-3 py-1 text-ui-12 text-muted-foreground transition-colors hover:bg-muted hover:text-foreground [&::-webkit-details-marker]:hidden">
        <HugeiconsIcon icon={heartbeat ? FavouriteIcon : Clock01Icon} strokeWidth={1.75} className="size-3.5" />
        {heartbeat ? t("claw.delivery.heartbeatBrief") : t("claw.delivery.jobBrief", { name: meta.job ?? "" })}
        <HugeiconsIcon icon={ChevronDownStandardIcon} strokeWidth={2} className="size-3 transition-transform group-open/brief:rotate-180" />
      </summary>
      <div className="mt-2 flex justify-end">{children}</div>
    </details>
  );
};
