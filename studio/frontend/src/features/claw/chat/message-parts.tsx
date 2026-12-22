// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { useAuiState } from "@assistant-ui/react";
import {
  Alert02Icon,
  ArrowDown01Icon,
  Attachment01Icon,
  Clock01Icon,
  Download04Icon,
  FavouriteIcon,
  Telescope02Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import { TestTubeOutlineIcon } from "@/lib/hugeicons-derived";
import { type FC, type ReactNode, useEffect, useState } from "react";
import { AudioPlayer } from "@/components/assistant-ui/audio-player";
import { authFetch } from "@/features/auth";
import { useT } from "@/i18n";
import { downloadFile, isDownloadCancelled } from "@/lib/native-files";
import { cn } from "@/lib/utils";
import { TelegramLogo } from "../telegram-logo";
import { clawSentFileUrl, clawWorkspaceFileUrl } from "../api";
import { useInClawThread } from "../claw-thread-context";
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

/** An object URL for a claw file, read with the session's credentials (an <img> cannot send them). */
function useClawFileUrl(url: string | null): string | null {
  const [objectUrl, setObjectUrl] = useState<string | null>(null);
  useEffect(() => {
    if (!url) return;
    let revoked = false;
    let made: string | null = null;
    void authFetch(url)
      .then((response) => (response.ok ? response.blob() : null))
      .then((blob) => {
        if (!blob || revoked) return;
        made = URL.createObjectURL(blob);
        setObjectUrl(made);
      })
      .catch(() => {});
    return () => {
      revoked = true;
      if (made) URL.revokeObjectURL(made);
    };
  }, [url]);
  return objectUrl;
}

async function download(url: string, name: string): Promise<void> {
  const response = await authFetch(url);
  if (!response.ok) return;
  try {
    await downloadFile(await response.blob(), name);
  } catch (error) {
    if (!isDownloadCancelled(error)) throw error;
  }
}

function sizeLabel(bytes: number | undefined): string {
  if (!bytes) return "";
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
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

const FileChip: FC<{ name: string; detail: string; url: string }> = ({ name, detail, url }) => {
  const t = useT();
  return (
    <button
      type="button"
      onClick={() => void download(url, name)}
      title={t("claw.message.download", { name })}
      className="flex max-w-64 items-center gap-2 rounded-md border border-border/70 bg-background px-3 py-2 text-left text-ui-13 transition-colors hover:bg-muted"
    >
      <HugeiconsIcon icon={Attachment01Icon} strokeWidth={1.75} className="size-4 shrink-0 text-muted-foreground" />
      <span className="min-w-0 flex-1">
        <span className="block truncate font-medium">{name}</span>
        {detail ? <span className="block truncate text-muted-foreground">{detail}</span> : null}
      </span>
      <HugeiconsIcon icon={Download04Icon} strokeWidth={1.75} className="size-4 shrink-0 text-muted-foreground" />
    </button>
  );
};

const ImageTile: FC<{ url: string; name: string; caption?: string; align: "start" | "end" }> = ({
  url,
  name,
  caption,
  align,
}) => {
  const src = useClawFileUrl(url);
  return (
    <figure className={cn("flex max-w-72 flex-col gap-1", align === "end" ? "items-end" : "items-start")}>
      {src ? (
        <button type="button" onClick={() => void download(url, name)} className="block">
          <img
            src={src}
            alt={caption || name}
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

/** An audio file as a player, fetched as ImageTile fetches an image, with the name and detail a FileChip shows. */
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

export const ClawMessageFiles: FC = () => {
  const meta = useClawMeta();
  const files = meta?.files ?? [];
  if (files.length === 0) return null;
  return (
    <div className="flex flex-wrap justify-end gap-2" data-claw-files="sent-by-owner">
      {files.map((file) => {
        if (!file.path) return null;
        const url = clawWorkspaceFileUrl(file.path);
        if (isAudio(file)) {
          return <AudioTile key={file.path} url={url} name={file.name} detail={sizeLabel(file.bytes)} align="end" />;
        }
        return file.kind === "image" ? (
          <ImageTile key={file.path} url={url} name={file.name} align="end" />
        ) : (
          <FileChip key={file.path} name={file.name} detail={sizeLabel(file.bytes)} url={url} />
        );
      })}
    </div>
  );
};

export const ClawSentFiles: FC = () => {
  const meta = useClawMeta();
  const files = (meta?.files ?? []).filter((file) => file.id);
  if (files.length === 0) return null;
  return (
    <div className="mt-2 flex flex-wrap gap-2" data-claw-files="sent-by-claw">
      {files.map((file) => {
        const url = clawSentFileUrl(file.id as string, file.name);
        const detail = [file.caption, sizeLabel(file.size)].filter(Boolean).join(" · ");
        if (isAudio(file)) {
          return <AudioTile key={file.id} url={url} name={file.name} detail={detail} align="start" />;
        }
        return (file.mime ?? "").startsWith("image/") ? (
          <ImageTile key={file.id} url={url} name={file.name} caption={file.caption} align="start" />
        ) : (
          <FileChip key={file.id} name={file.name} detail={detail} url={url} />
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
  const meta = useClawMeta();
  const zone = useClawStore((state) => state.status?.timezone) || undefined;
  const delivery = meta?.delivery;
  if (!delivery) return null;
  const time = typeof delivery.at === "number" ? clawTime(delivery.at, zone) : "";
  const alert = delivery.kind === "alert";
  const source = delivery.jobKind;
  const who =
    source === "heartbeat" || source === "training" || source === "research"
      ? t(`claw.delivery.${source}`)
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
      {time ? <span className="opacity-80">· {time}</span> : null}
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
        <HugeiconsIcon icon={ArrowDown01Icon} strokeWidth={2} className="size-3 transition-transform group-open/brief:rotate-180" />
      </summary>
      <div className="mt-2 flex justify-end">{children}</div>
    </details>
  );
};
