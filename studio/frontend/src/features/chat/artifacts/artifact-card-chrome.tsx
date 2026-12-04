// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

// The look the chat's preview cards share: the HTML and React card, and the card for an HTML file a tool wrote.

import { cn } from "@/lib/utils";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";

export const ARTIFACT_CARD_SURFACE_CLASS =
  "group/artifact-card relative flex min-h-[calc(72px*var(--ui-space-scale,1))] items-center gap-3.5 overflow-hidden rounded-2xl border border-border/70 bg-muted/15 py-3 pl-3 pr-3.5 transition-colors dark:border-transparent dark:bg-[color-mix(in_oklab,var(--foreground)_calc(8%*var(--contrast-wash-gain,1)),transparent)]";
export const ARTIFACT_CARD_HOVER_CLASS =
  "hover:bg-muted/25 dark:hover:bg-[color-mix(in_oklab,var(--foreground)_calc(10%*var(--contrast-wash-gain,1)),transparent)]";
/** The whole card as one button, under the text and the split button. */
export const ARTIFACT_CARD_OVERLAY_CLASS =
  "absolute inset-0 z-0 cursor-pointer rounded-2xl focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring disabled:cursor-default";
export const ARTIFACT_CARD_ICON_DISC_CLASS =
  "pointer-events-none relative flex size-[calc(48px*var(--ui-space-scale,1))] shrink-0 items-center justify-center rounded-full bg-[color-mix(in_oklab,var(--foreground)_calc(7%*var(--contrast-wash-gain,1)),transparent)] dark:bg-[color-mix(in_oklab,var(--foreground)_calc(11%*var(--contrast-wash-gain,1)),transparent)]";
export const ARTIFACT_CARD_TEXT_CLASS = "pointer-events-none relative grid min-w-0 flex-1 gap-1";
export const ARTIFACT_CARD_TITLE_CLASS = "truncate text-ui-15 font-medium leading-tight text-foreground";
export const ARTIFACT_CARD_SUBTITLE_CLASS = "truncate text-sm leading-tight text-muted-foreground";
export const ARTIFACT_CARD_SPLIT_CLASS =
  "relative z-10 flex h-9 shrink-0 items-stretch gap-px overflow-hidden rounded-full text-sm text-foreground";
export const ARTIFACT_CARD_SPLIT_PRIMARY_CLASS =
  "btn-fill cursor-pointer pl-3.5 pr-2.5 transition-colors focus-visible:bg-[rgb(0_0_0_/_calc(0.09*var(--contrast-wash-gain,1)))] focus-visible:outline-none disabled:cursor-default disabled:hover:bg-[rgb(0_0_0_/_calc(0.06*var(--contrast-wash-gain,1)))] dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:disabled:hover:bg-[rgb(255_255_255_/_calc(0.06*var(--contrast-wash-gain,1)))]";
export const ARTIFACT_CARD_SPLIT_TRIGGER_CLASS =
  "btn-fill flex cursor-pointer items-center pl-1.5 pr-2.5 text-muted-foreground transition-colors hover:text-foreground focus-visible:bg-[rgb(0_0_0_/_calc(0.09*var(--contrast-wash-gain,1)))] focus-visible:outline-none aria-expanded:bg-[rgb(0_0_0_/_calc(0.09*var(--contrast-wash-gain,1)))] disabled:cursor-default dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:aria-expanded:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]";
export const ARTIFACT_CARD_MENU_CLASS =
  "min-w-56 rounded-lg p-1 [&_[data-slot=dropdown-menu-separator]]:mx-3 [&_[data-slot=dropdown-menu-separator]]:my-1.5";

// Same slot for every glyph so labels line up.
export function MenuGlyph({ icon, className }: { icon: IconSvgElement; className?: string }) {
  return (
    <span aria-hidden={true} className="flex size-4.5 shrink-0 items-center justify-center">
      <HugeiconsIcon icon={icon} strokeWidth={1.75} className={cn("size-4", className)} />
    </span>
  );
}
