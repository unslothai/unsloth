// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import "@/i18n/en/surfaces";
import { useDetachThreadFromBottom } from "@/components/assistant-ui/use-intent-aware-autoscroll";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useT } from "@/i18n";
import { Copy01Icon } from "@/lib/copy-icon";
import { copyToClipboard } from "@/lib/copy-to-clipboard";
import { ExpandArrowsIcon } from "@/lib/expand-icons";
import { isDownloadCancelled } from "@/lib/native-files";
import { toast } from "@/lib/toast";
import { CodeXmlIcon, Download01Icon, MoreHorizontalIcon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactNode, useCallback, useRef, useState } from "react";
import { canExpand } from "./live-expand";
import { useLiveReply } from "./live-reply";

export function useCodeView() {
  const place = useRef<HTMLDivElement>(null);
  const [showCode, setCodeShown] = useState(false);
  const detachFromBottom = useDetachThreadFromBottom();
  const { running = false } = useLiveReply() ?? {};
  // The button that was pressed goes away, so the block takes the keyboard. A menu or the large view
  // hands it back to that button as it closes, hence the wait.
  const keepFocus = useCallback(() => {
    window.setTimeout(() => place.current?.focus({ preventScroll: true }));
  }, []);
  const setShowCode = (code: boolean) => {
    if (code && !running) detachFromBottom();
    setCodeShown(code);
    keepFocus();
  };
  return { place, showCode, setShowCode, keepFocus };
}

export function CodeWithNote({ note, code }: { note: ReactNode; code: ReactNode }) {
  return (
    <div className="aui-live-code my-4">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-muted-foreground text-sm">{note}</div>
      {code}
    </div>
  );
}

export function LiveButton({
  label,
  onClick,
  children,
}: {
  label: string;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button type="button" title={label} aria-label={label} onClick={onClick}>
      {children}
    </button>
  );
}

export function LiveActions({
  source,
  onCode,
  onDownload,
  onExpand,
  children,
  more,
}: {
  source: string;
  onCode: () => void;
  onDownload: () => Promise<unknown>;
  onExpand: () => void;
  children?: ReactNode;
  more?: ReactNode;
}) {
  const t = useT();
  const [menuOpen, setMenuOpen] = useState(false);
  const copy = async () => {
    if (await copyToClipboard(source)) toast.success(t("browser.file.copied"));
    else toast.error(t("linkMenu.copyFailed"));
  };
  const download = async () => {
    try {
      await onDownload();
    } catch (error) {
      if (!isDownloadCancelled(error)) toast.error(t("liveReplies.saveFailed"));
    }
  };
  return (
    <div className="aui-live-actions" data-menu-open={menuOpen || undefined}>
      {children}
      {canExpand && (
        <LiveButton label={t("chatExtras.promptEnhance.expand")} onClick={onExpand}>
          <HugeiconsIcon icon={ExpandArrowsIcon} className="size-3.5" />
        </LiveButton>
      )}
      <DropdownMenu open={menuOpen} onOpenChange={setMenuOpen}>
        <DropdownMenuTrigger asChild={true}>
          <button type="button" title={t("library.menu.moreActions")} aria-label={t("library.menu.moreActions")}>
            <HugeiconsIcon icon={MoreHorizontalIcon} strokeWidth={1.75} className="size-4" />
          </button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" sideOffset={4} className="w-auto min-w-40">
          <DropdownMenuItem onSelect={onCode}>
            <HugeiconsIcon icon={CodeXmlIcon} strokeWidth={1.75} />
            {t("chatFiles.summary.code")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => void copy()}>
            <HugeiconsIcon icon={Copy01Icon} strokeWidth={1.75} />
            {t("messageActions.copy")}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => void download()}>
            <HugeiconsIcon icon={Download01Icon} strokeWidth={1.75} />
            {t("imageViewer.download")}
          </DropdownMenuItem>
          {more}
        </DropdownMenuContent>
      </DropdownMenu>
    </div>
  );
}
