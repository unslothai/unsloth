// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { UsageProgress } from "@/components/ui/progress";
import { SidebarMenuItem, useSidebar } from "@/components/ui/sidebar";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { UsageRing } from "@/features/chat/components/context-usage-bar";
import { getSeverityColor } from "@/features/chat/lib/context-usage-bar-state";
import { useLocale, useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { type ReactElement, useRef, useState } from "react";
import { toast } from "sonner";
import {
  SCOPE_LABELS,
  formatPercent,
  fullestMeter,
  usedPercent,
} from "./limit";
import { type LimitDialog, LimitDialogs } from "./limit-dialogs";
import { LimitMeters, periodAndReset } from "./limit-meters";
import { continueStoppedReply } from "./stopped-reply";
import { useTokenLimit } from "./store";

/** Above the account button on every page while a limit is set; opens to the details. */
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
  const status = meter.reached
    ? t("tokenLimit.reached")
    : formatPercent(meter, locale);
  const scope = SCOPE_LABELS[meter.scope];
  const title = scope
    ? `${t("tokenLimit.title")} · ${t(scope)}`
    : t("tokenLimit.title");
  const label = `${title}: ${status}`;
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
    <SidebarMenuItem>
      <Popover open={shown} onOpenChange={setShown}>
        <Tooltip>
          <TooltipTrigger asChild={true}>
            <PopoverTrigger asChild={true}>
              <button
                ref={trigger}
                type="button"
                aria-label={label}
                className={cn(
                  "flex w-full cursor-pointer flex-col gap-1.5 rounded-[10px] px-2 py-1.5 text-ui-11p5 text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground data-open:bg-sidebar-accent data-open:text-foreground focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-ring",
                  "group-data-[collapsible=icon]:mx-auto group-data-[collapsible=icon]:size-[calc(34px*var(--ui-space-scale,1))] group-data-[collapsible=icon]:items-center group-data-[collapsible=icon]:justify-center group-data-[collapsible=icon]:rounded-full group-data-[collapsible=icon]:p-0",
                  "[--track:rgb(0_0_0_/_calc(0.14*var(--contrast-wash-gain,1)))] dark:[--track:rgb(255_255_255_/_calc(0.2*var(--contrast-wash-gain,1)))]",
                )}
              >
                <span className="flex w-full items-baseline justify-between gap-2 group-data-[collapsible=icon]:hidden">
                  <span className="truncate">{title}</span>
                  <span className="shrink-0 tabular-nums">{status}</span>
                </span>
                <UsageProgress
                  value={percent}
                  className="h-1 group-data-[collapsible=icon]:hidden"
                />
                <span className="hidden group-data-[collapsible=icon]:block">
                  <UsageRing
                    percent={percent}
                    stroke={getSeverityColor(percent).stroke}
                  />
                </span>
              </button>
            </PopoverTrigger>
          </TooltipTrigger>
          <TooltipContent
            side="right"
            className="tooltip-compact"
            hidden={isMobile || state !== "collapsed" || shown}
          >
            {label}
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
    </SidebarMenuItem>
  );
}
