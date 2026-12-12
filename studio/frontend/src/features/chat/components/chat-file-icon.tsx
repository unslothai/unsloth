// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { cn } from "@/lib/utils";
import {
  BrowserIcon,
  Csv01Icon,
  Doc01Icon,
  File01Icon,
  FileAudioIcon,
  FileVideoIcon,
  FileZipIcon,
  Html5Icon,
  Image01Icon,
  JavaScriptIcon,
  Pdf01Icon,
  PythonIcon,
  SourceCodeIcon,
  Txt01Icon,
  Xls01Icon,
} from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ChatFile } from "../lib/chat-files";

type Icon = typeof File01Icon;
type Tone =
  | "code"
  | "web"
  | "image"
  | "doc"
  | "data"
  | "media"
  | "archive"
  | "plain";

const BY_EXTENSION: Record<string, [Icon, Tone]> = {
  html: [Html5Icon, "web"],
  htm: [Html5Icon, "web"],
  js: [JavaScriptIcon, "code"],
  mjs: [JavaScriptIcon, "code"],
  cjs: [JavaScriptIcon, "code"],
  jsx: [JavaScriptIcon, "code"],
  ts: [JavaScriptIcon, "code"],
  tsx: [JavaScriptIcon, "code"],
  py: [PythonIcon, "code"],
  pdf: [Pdf01Icon, "doc"],
  doc: [Doc01Icon, "doc"],
  docx: [Doc01Icon, "doc"],
  txt: [Txt01Icon, "plain"],
  md: [Txt01Icon, "plain"],
  log: [Txt01Icon, "plain"],
  csv: [Csv01Icon, "data"],
  tsv: [Csv01Icon, "data"],
  xls: [Xls01Icon, "data"],
  xlsx: [Xls01Icon, "data"],
  zip: [FileZipIcon, "archive"],
  gz: [FileZipIcon, "archive"],
  tar: [FileZipIcon, "archive"],
  mp4: [FileVideoIcon, "media"],
  webm: [FileVideoIcon, "media"],
  mov: [FileVideoIcon, "media"],
  mp3: [FileAudioIcon, "media"],
  wav: [FileAudioIcon, "media"],
  ogg: [FileAudioIcon, "media"],
  flac: [FileAudioIcon, "media"],
  m4a: [FileAudioIcon, "media"],
};

const BY_KIND: Record<ChatFile["kind"], [Icon, Tone]> = {
  code: [SourceCodeIcon, "code"],
  html: [BrowserIcon, "web"],
  image: [Image01Icon, "image"],
  file: [File01Icon, "plain"],
};

const TONE: Record<Tone, string> = {
  code: "bg-sky-500/10 text-sky-600 dark:text-sky-400",
  web: "bg-orange-500/10 text-orange-600 dark:text-orange-400",
  image: "bg-violet-500/10 text-violet-600 dark:text-violet-400",
  doc: "bg-rose-500/10 text-rose-600 dark:text-rose-400",
  data: "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400",
  media: "bg-pink-500/10 text-pink-600 dark:text-pink-400",
  archive: "bg-amber-500/10 text-amber-600 dark:text-amber-400",
  plain: "bg-wash-6 text-muted-foreground",
};

/** The sandbox path keeps the extension a renamed duplicate loses (archive.tar-2.gz). */
export function chatFileExtension(file: ChatFile): string {
  const name = file.sandbox?.name ?? file.name;
  const base = name.slice(name.lastIndexOf("/") + 1);
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(dot + 1).toLowerCase() : "";
}

export function ChatFileIcon({
  file,
  className,
}: {
  file: ChatFile;
  className?: string;
}) {
  const [icon, tone] =
    file.kind === "image"
      ? BY_KIND.image
      : (BY_EXTENSION[chatFileExtension(file)] ?? BY_KIND[file.kind]);
  return (
    <span
      aria-hidden="true"
      className={cn(
        "grid size-7 shrink-0 place-items-center rounded-lg",
        TONE[tone],
        className,
      )}
    >
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className="size-4" />
    </span>
  );
}
