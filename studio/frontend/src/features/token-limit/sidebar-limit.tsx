// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { useSidebar } from "@/components/ui/sidebar";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { UsageRing } from "@/features/chat/components/context-usage-bar";
import { useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { type ReactElement, useRef, useState } from "react";
import { toast } from "sonner";
import {
  SCOPE_LABELS,
  type TokenLimitMeter,
  formatPercent,
  fullestMeter,
  usedPercent,
} from "./limit";
import { type LimitDialog, LimitDialogs } from "./limit-dialogs";
import { LimitMeters, periodAndReset } from "./limit-meters";
import { continueStoppedReply } from "./stopped-reply";
import { useTokenLimit } from "./store";

/** The colours of the bar in the details. */
function ringColor(percent: number): string {
  if (percent >= 90) return "stroke-[#df4530] dark:stroke-[#ef5b40]";
  return percent >= 70 ? "stroke-amber-500" : "stroke-control-accent";
}

/** A ring in the account row on every page while a limit is set: a summary on hover, the details on click. */
export function SidebarLimit(): ReactElement | null {
  const t = useT();
  const locale = useLocale();
  const limit = useTokenLimit();
  const { isMobile, state, setOpenMobile } = useSidebar();
  const trigger = useRef<HTMLButtonElement>(null);
  const [shown, setShown] = useState(false);
  const [dialog, setDialog] = useState<LimitDialog>(null);
  const meter = fullestMeter(limit);
  if (!(limit && meter)) return null;

  const percent = usedPercent(meter);
  const summary = (of: TokenLimitMeter) =>
    `${t(SCOPE_LABELS[of.scope] ?? "tokenLimit.title")}: ${of.reached ? t("tokenLimit.reached") : formatPercent(of, locale)}`;
  const label =
    meter.scope === "all"
      ? summary(meter)
      : `${t("tokenLimit.title")} · ${summary(meter)}`;
  const show = (next: LimitDialog) => {
    // Where the dialog returns the focus: the button pressed goes with the popover.
    trigger.current?.focus();
    setShown(false);
    setDialog(next);
  };
  const onAllowed = () => {
    setOpenMobile(false);
    if (!continueStoppedReply()) toast(t("tokenLimit.ready"));
  };

  return (
    <>
      <Popover open={shown} onOpenChange={setShown}>
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <PopoverTrigger asChild={true}>
              <button
                ref={trigger}
                type="button"
                aria-label={label}
                className={cn(
                  "absolute right-[calc(8px+34px*var(--ui-space-scale,1))] top-1/2 z-10 flex size-[calc(32px*var(--ui-space-scale,1))] -translate-y-1/2 cursor-pointer items-center justify-center rounded-full transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring [&_svg]:size-[calc(18px*var(--ui-space-scale,1))]",
                  "hover:bg-[rgb(0_0_0_/_calc(0.1*var(--contrast-wash-gain,1)))] data-open:bg-[rgb(0_0_0_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:data-open:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]",
                  "[--track:rgb(0_0_0_/_calc(0.14*var(--contrast-wash-gain,1)))] dark:[--track:rgb(255_255_255_/_calc(0.2*var(--contrast-wash-gain,1)))]",
                  // On the collapsed rail it stands above the avatar.
                  "group-data-[collapsible=icon]:static group-data-[collapsible=icon]:mx-auto group-data-[collapsible=icon]:mb-2 group-data-[collapsible=icon]:translate-y-0",
                )}
              >
                <UsageRing percent={percent} stroke={ringColor(percent)} />
              </button>
            </PopoverTrigger>
          </TooltipTrigger>
          <TooltipContent
            side={state === "collapsed" ? "right" : "top"}
            hidden={isMobile || shown}
          >
            <span className="flex flex-col">
              {limit.meters
                .filter((each) => each.limit !== null)
                .map((each) => (
                  <span key={each.scope}>{summary(each)}</span>
                ))}
              <span className="opacity-70">
                {periodAndReset(limit, t, locale)}
              </span>
            </span>
          </TooltipContent>
        </Tooltip>
        <PopoverContent
          side="top"
          align="start"
          sideOffset={8}
          className="w-80"
          aria-label={t("tokenLimit.title")}
        >
          <div>
            <p className="font-medium">{t("tokenLimit.title")}</p>
            <p className="text-xs text-muted-foreground">
              {periodAndReset(limit, t, locale)}
            </p>
          </div>
          <LimitMeters limit={limit} />
          {meter.reached && limit.extra_reply === "ready" ? (
            <p className="text-xs text-muted-foreground">
              {t("tokenLimit.ready")}
            </p>
          ) : null}
          <div className="flex flex-wrap justify-end gap-2">
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => show("settings")}
            >
              {t("tokenLimit.change")}
            </Button>
            {meter.reached && limit.extra_reply === "available" ? (
              <Button
                type="button"
                size="sm"
                variant="dark"
                onClick={() => show("once")}
              >
                {t("tokenLimit.once")}
              </Button>
            ) : null}
          </div>
        </PopoverContent>
      </Popover>
      <LimitDialogs
        limit={limit}
        open={dialog}
        onAllowed={onAllowed}
        onClose={() => setDialog(null)}
      />
    </>
  );
}
