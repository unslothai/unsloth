// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { KIND_ICONS, fileKind } from "@/features/library";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import type { ChatFile } from "../lib/chat-files";

/** The browser toolbar's icon button: a rounded square with a light ink wash on hover. */
export const CHAT_FILE_ICON_BUTTON =
  "flex size-7 shrink-0 cursor-pointer items-center justify-center rounded-[10px] text-muted-foreground transition-colors hover:bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring data-open:bg-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-wash-gain,1)),transparent)] data-open:text-foreground max-md:size-8";

/** The sandbox path keeps the extension a renamed duplicate loses (archive.tar-2.gz). */
export function chatFileExtension(file: ChatFile): string {
  const name = file.sandbox?.name ?? file.name;
  const base = name.slice(name.lastIndexOf("/") + 1);
  const dot = base.lastIndexOf(".");
  return dot > 0 ? base.slice(dot + 1).toLowerCase() : "";
}

/** The Library's file-type glyph, so a file looks the same here as on the Library page. */
export function ChatFileIcon({
  file,
  className,
}: {
  file: ChatFile;
  className?: string;
}) {
  const name = file.sandbox?.name ?? file.name;
  const kind =
    file.kind === "image"
      ? "image"
      : fileKind({
          name,
          contentType: file.kind === "html" ? "text/html" : "",
        });
  return (
    <HugeiconsIcon
      icon={KIND_ICONS[kind]}
      strokeWidth={1.5}
      aria-hidden="true"
      className={cn("size-4 shrink-0 text-muted-foreground", className)}
    />
  );
}
