// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { usePlusMenuHintOnScreen } from "@/components/assistant-ui/plus-menu-hint";
import { CLOSE, Icon } from "@/components/intro-dialog";
import { useT } from "@/i18n";
import { ChevronRightStandardIcon } from "@/lib/chevron-icons";
import { cn } from "@/lib/utils";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon } from "@hugeicons/react";
import type { FC, ReactNode } from "react";

export const AnnouncementCard: FC<{
  title: string;
  art: ReactNode;
  onOpen: () => void;
  onDismiss: () => void;
  className?: string;
  /** Padding that keeps the title off wider art. */
  artRoom?: string;
}> = ({ title, art, onOpen, onDismiss, className, artRoom }) => {
  const t = useT();
  const underHint = usePlusMenuHintOnScreen();
  return (
    <div
      className={cn(
        "flex justify-center px-2 fade-in slide-in-from-bottom-2 animate-in duration-500",
        "[@media(max-height:34rem)]:hidden",
        className,
      )}
      data-composer-announcement=""
      data-under-hint={underHint ? "" : undefined}
    >
      <div className="relative w-full max-w-[calc(420px*var(--ui-space-scale,1))]">
        <button
          type="button"
          onClick={onOpen}
          className={cn(
            "group/card announcement-surface glass-float-surface relative flex h-[calc(108px*var(--ui-space-scale,1))] w-full items-center overflow-hidden rounded-[calc(20px*var(--ui-space-scale,1))] bg-white ps-6 pe-[calc(168px*var(--ui-space-scale,1))] text-start shadow-[var(--composer-shadow)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring dark:bg-card",
            artRoom,
          )}
        >
          <span className="flex min-w-0 flex-col gap-1">
            <span className="font-heading font-semibold text-foreground text-balance text-ui-17 max-[25rem]:text-ui-15 leading-tight tracking-[-0.015em]">
              {title}
            </span>
            <span className="inline-flex items-center gap-0.5 text-muted-foreground text-xs">
              {t("composerModelPicker.announcement.learnMore")}
              <HugeiconsIcon
                icon={ChevronRightStandardIcon}
                strokeWidth={2}
                className="size-3.5 rtl:rotate-180"
              />
            </span>
          </span>
          {art}
        </button>
        <button
          type="button"
          onClick={onDismiss}
          aria-label={t("composerModelPicker.announcement.hideCard")}
          className={cn(CLOSE, "absolute end-2.5 top-2.5 size-6")}
        >
          <Icon icon={Cancel01Icon} className="size-3" />
        </button>
      </div>
    </div>
  );
};
