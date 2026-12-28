// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import cardDark from "@/assets/side-panel-card-dark.webp?inline";
import cardLight from "@/assets/side-panel-card-light.webp?inline";
import introDark from "@/assets/side-panel-intro-dark.webp?inline";
import introLight from "@/assets/side-panel-intro-light.webp?inline";
import "@/i18n/en/surfaces";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { Cancel01Icon } from "@hugeicons/core-free-icons";
import { HugeiconsIcon, type IconSvgElement } from "@hugeicons/react";
import type { ComponentProps, FC, ReactNode } from "react";

export const EDGE =
  "ring-1 ring-[color-mix(in_oklab,var(--foreground)_calc(6%*var(--contrast-edge-gain,1)),transparent)]";
export const SHEET = cn(EDGE, "bg-white shadow-[var(--popup-shadow)] dark:bg-card");
export const CLOSE =
  "flex cursor-pointer items-center justify-center rounded-full bg-background/60 dark:bg-background/40 text-foreground/70 backdrop-blur-md transition-colors hover:bg-background hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring";
export const INSET =
  "bg-[color-mix(in_oklab,var(--foreground)_calc(5%*var(--contrast-wash-gain,1)),transparent)]";

/** Pictures: live blurs held 190 MB of video memory in WebKitGTK while on screen. */
const ARTWORK = {
  card: [cardLight, cardDark],
  intro: [introLight, introDark],
};

export const Backdrop: FC<{ art: keyof typeof ARTWORK; className?: string }> = ({
  art,
  className,
}) => (
  <span
    className={cn(
      "absolute inset-0 block overflow-hidden bg-[#97e8ca] dark:bg-[#1f3f35]",
      className,
    )}
  >
    {ARTWORK[art].map((picture, dark) => (
      <span
        key={picture}
        className={cn(
          "absolute inset-0 bg-[length:100%_100%] forced-colors:hidden",
          dark ? "not-dark:hidden" : "dark:hidden",
        )}
        style={{ backgroundImage: `url("${picture}")` }}
      />
    ))}
  </span>
);

export const Bar: FC<{ className?: string }> = ({ className }) => (
  <span
    className={cn("block h-1.5 rounded-full bg-muted-foreground/20", className)}
  />
);

export const Icon: FC<{ icon: IconSvgElement; className?: string }> = ({
  icon,
  className,
}) => (
  <HugeiconsIcon
    icon={icon}
    strokeWidth={1.75}
    className={cn("size-3.5 shrink-0", className)}
  />
);

export const FEATURE_ICON = "mt-0.5 size-4 text-primary";

export interface IntroPage {
  id: string;
  title: string;
  description: string;
  features: readonly {
    icon: IconSvgElement | ReactNode;
    name?: string;
    text: string;
  }[];
  scene: ReactNode;
}

const isSvg = (icon: IconSvgElement | ReactNode): icon is IconSvgElement =>
  Array.isArray(icon);

const PageText: FC<{ page: IntroPage; shown: boolean }> = ({ page, shown }) => {
  const Title = shown ? DialogTitle : "p";
  const Description = shown ? DialogDescription : "p";
  return (
    <div
      aria-hidden={!shown}
      className={cn(
        "flex flex-col gap-1.5 [grid-area:1/1]",
        !shown && "invisible",
      )}
    >
      <Title className="text-balance font-heading font-semibold text-[1.35rem] leading-tight tracking-[-0.02em]">
        {page.title}
      </Title>
      <Description className="text-pretty text-ui-14 leading-relaxed">
        {page.description}
      </Description>
      <ul className="mt-2.5 flex flex-col gap-2.5 text-foreground text-ui-13">
        {page.features.map(({ icon, name, text }) =>
          name ? (
            <li key={text} className="flex items-center gap-3.5 not-last:mb-1">
              <span className="flex size-9 shrink-0 items-center justify-center rounded-full bg-primary/10 text-primary">
                {isSvg(icon) ? <Icon icon={icon} className="size-4.5" /> : icon}
              </span>
              <span className="grid min-w-0 gap-0.5">
                <span className="font-medium text-ui-14">{name}</span>
                <span className="text-pretty text-muted-foreground">
                  {text}
                </span>
              </span>
            </li>
          ) : (
            <li key={text} className="flex items-start gap-3">
              {isSvg(icon) ? (
                <Icon icon={icon} className={FEATURE_ICON} />
              ) : (
                icon
              )}
              {text}
            </li>
          ),
        )}
      </ul>
    </div>
  );
};

export function IntroDialog({
  open,
  onOpenChange,
  pages,
  at,
  onAt,
  finish,
  onFinish,
  onCloseAutoFocus,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  pages: readonly IntroPage[];
  at: number;
  onAt: (at: number) => void;
  finish: ReactNode;
  onFinish: () => void;
  onCloseAutoFocus?: ComponentProps<typeof DialogContent>["onCloseAutoFocus"];
}) {
  const t = useT();
  const last = at === pages.length - 1;
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent
        showCloseButton={false}
        className="content-start gap-0 p-0 sm:max-w-[calc(31rem*var(--ui-space-scale,1))]"
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          (event.currentTarget as HTMLElement | null)?.focus();
        }}
        onCloseAutoFocus={onCloseAutoFocus}
      >
        <DialogClose asChild={true}>
          <button
            type="button"
            aria-label={t("common.close")}
            className={cn(
              CLOSE,
              "absolute end-3 top-3 z-10 size-7 max-sm:fixed max-sm:top-[calc(0.75rem+var(--studio-window-chrome-top,0px))]",
            )}
          >
            <Icon icon={Cancel01Icon} />
          </button>
        </DialogClose>
        <div
          aria-hidden="true"
          className="relative h-[calc(248px*var(--ui-space-scale,1))] select-none overflow-hidden"
        >
          <Backdrop art="intro" />
          <div
            key={pages[at].id}
            className="absolute inset-0 motion-safe:fade-in motion-safe:slide-in-from-bottom-2 motion-safe:animate-in motion-safe:duration-300"
          >
            {pages[at].scene}
          </div>
        </div>
        <div aria-live="polite" className="grid px-7 pt-6">
          {pages.map((page, index) => (
            <PageText key={page.id} page={page} shown={index === at} />
          ))}
        </div>
        <div className="flex items-center justify-between px-7 pt-7 pb-6">
          <div className="-ms-1.5 flex">
            {pages.map(({ id }, index) => (
              <button
                key={id}
                type="button"
                onClick={() => onAt(index)}
                aria-label={t("composerModelPicker.announcement.page", {
                  page: index + 1,
                })}
                aria-current={index === at ? "step" : undefined}
                className="group/dot flex h-6 cursor-pointer items-center rounded-full px-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              >
                <span
                  className={cn(
                    "block h-1.5 rounded-full transition-all duration-300",
                    index === at
                      ? "w-5 bg-foreground"
                      : "w-1.5 bg-muted-foreground/30 group-hover/dot:bg-muted-foreground/60",
                  )}
                />
              </button>
            ))}
          </div>
          <Button
            variant="dark"
            size="hero"
            className="gap-2 px-5 py-2 text-ui-14"
            onClick={() => (last ? onFinish() : onAt(at + 1))}
          >
            {last ? finish : t("composerModelPicker.announcement.next")}
          </Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
