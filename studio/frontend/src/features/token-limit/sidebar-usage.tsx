// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
import {
  Popover,
  PopoverContent,
  PopoverTrigger,
} from "@/components/ui/popover";
import { useSidebar } from "@/components/ui/sidebar";
import { Skeleton } from "@/components/ui/skeleton";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { UsageRing } from "@/features/chat/components/context-usage-bar";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { useLocale, useT } from "@/i18n";
import { UsageIcon } from "@/lib/hugeicons-derived";
import { useTimeFormat } from "@/lib/time-format";
import { cn } from "@/lib/utils";
import { HugeiconsIcon } from "@hugeicons/react";
import { type ReactElement, Suspense, lazy, useRef, useState } from "react";
import { toast } from "sonner";
import {
  SCOPE_LABELS,
  type TokenLimitMeter,
  asPercent,
  formatPercent,
  fullestMeter,
  usedPercent,
} from "./limit";
import { isCloudConnection } from "./cloud-connection";
import { type LimitDialog, LimitDialogs } from "./limit-dialogs";
import { LimitMeters, periodAndReset } from "./limit-meters";
import { continueStoppedReply } from "./stopped-reply";
import {
  useTokenLimit,
  useTokenLimitIsOn,
  useTokenLimitSettled,
} from "./store";
import { SubscriptionMeters } from "./subscription-meters";
import {
  currentWindows,
  refreshSubscriptionUsage,
  useSubscriptionUsage,
  useSubscriptionsSettled,
  useWatchSubscriptionUsage,
  windowLabel,
  windowPercent,
} from "./subscription-usage";

const UsageSummary = lazy(() =>
  import("@/features/usage/usage-summary").then((module) => ({
    default: module.UsageSummary,
  })),
);

function ringColor(percent: number): string {
  if (percent >= 90) return "stroke-[#df4530] dark:stroke-[#ef5b40]";
  return percent >= 70 ? "stroke-amber-500" : "stroke-control-accent";
}

export function useSidebarUsageShown(): boolean {
  const cloud = useExternalProvidersStore((state) =>
    state.providers.some(isCloudConnection),
  );
  return useTokenLimitIsOn() || cloud;
}

export function SidebarUsage(): ReactElement | null {
  const t = useT();
  const locale = useLocale();
  const limit = useTokenLimit();
  const connected = useSubscriptionUsage();
  useWatchSubscriptionUsage(connected);
  useTimeFormat();
  const limitSettled = useTokenLimitSettled();
  const subscriptionsSettled = useSubscriptionsSettled(connected);
  const visible =
    useSidebarUsageShown() && limitSettled && subscriptionsSettled;
  const { isMobile, state, setOpenMobile } = useSidebar();
  const trigger = useRef<HTMLButtonElement>(null);
  const [shown, setShown] = useState(false);
  const [dialog, setDialog] = useState<LimitDialog>(null);
  const meter = fullestMeter(limit);
  const subscriptions = currentWindows(connected);

  const summary = (of: TokenLimitMeter) =>
    `${t(SCOPE_LABELS[of.scope] ?? "tokenLimit.title")}: ${of.reached ? t("tokenLimit.reached") : formatPercent(of, locale)}`;
  const tokens =
    limit && meter
      ? limit.meters
          .filter((each) => each.limit !== null)
          .map((each) => ({
            key: each.scope as string,
            percent: usedPercent(each),
            text: summary(each),
            title: each.scope === "all" ? null : t("tokenLimit.title"),
          }))
      : [];
  const windows = subscriptions.flatMap(({ id, name, windows: listed }) =>
    listed.map((each, index) => ({
      id,
      key: `${id}-${index}`,
      percent: windowPercent(each),
      text: `${windowLabel(each, t, locale)}: ${asPercent(windowPercent(each), locale)}`,
      title: name,
    })),
  );
  const fullest = [...tokens, ...windows].sort(
    (a, b) => b.percent - a.percent,
  )[0];
  const label = fullest
    ? [fullest.title, fullest.text].filter(Boolean).join(" · ")
    : t("shell.navigation.usage");
  const show = (next: LimitDialog) => {
    trigger.current?.focus();
    setShown(false);
    setDialog(next);
  };
  const onAllowed = () => {
    setOpenMobile(false);
    if (!continueStoppedReply()) toast(t("tokenLimit.ready"));
  };

  if (!visible) {
    return null;
  }
  return (
    <>
      <Popover
        open={shown}
        onOpenChange={(open) => {
          setShown(open);
          if (open) {
            void refreshSubscriptionUsage(
              connected.map(({ id }) => id),
              5_000,
            );
          }
        }}
      >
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
                  "group-data-[collapsible=icon]:static group-data-[collapsible=icon]:mx-auto group-data-[collapsible=icon]:mb-2 group-data-[collapsible=icon]:translate-y-0",
                )}
              >
                {fullest ? (
                  <UsageRing
                    percent={fullest.percent}
                    stroke={ringColor(fullest.percent)}
                  />
                ) : (
                  <HugeiconsIcon icon={UsageIcon} strokeWidth={1.75} />
                )}
              </button>
            </PopoverTrigger>
          </TooltipTrigger>
          <TooltipContent
            side={state === "collapsed" ? "right" : "top"}
            hidden={isMobile || shown}
          >
            <span className="flex flex-col">
              {fullest ? null : <span>{label}</span>}
              {tokens.map(({ key, text }) => (
                <span key={key}>{text}</span>
              ))}
              {limit && meter ? (
                <span className="opacity-70">
                  {periodAndReset(limit, t, locale)}
                </span>
              ) : null}
              {subscriptions.map(({ id, name }) => (
                <span key={id} className="flex flex-col">
                  <span className="opacity-70">{name}</span>
                  {windows
                    .filter((each) => each.id === id)
                    .map(({ key, text }) => (
                      <span key={key}>{text}</span>
                    ))}
                </span>
              ))}
            </span>
          </TooltipContent>
        </Tooltip>
        <PopoverContent
          side="top"
          align="start"
          sideOffset={8}
          collisionPadding={12}
          className="max-h-(--radix-popover-content-available-height) w-92 max-w-[calc(100vw-1.5rem)] overflow-y-auto"
          aria-label={t("shell.navigation.usage")}
        >
          <Suspense fallback={<Skeleton className="h-40 w-full rounded-lg" />}>
            <UsageSummary
              onOpen={() => {
                setShown(false);
                setOpenMobile(false);
              }}
            />
          </Suspense>
          <div className="border-t border-border/60" />
          {subscriptions.map((each) => (
            <SubscriptionMeters key={each.id} usage={each} />
          ))}
          {subscriptions.length > 0 && limit ? (
            <div className="border-t border-border/60" />
          ) : null}
          {limit ? (
            <>
              <div>
                <p className="font-medium">{t("tokenLimit.title")}</p>
                <p className="text-xs text-muted-foreground">
                  {meter
                    ? periodAndReset(limit, t, locale)
                    : t("tokenLimit.description")}
                </p>
              </div>
              {meter ? <LimitMeters limit={limit} /> : null}
              {meter?.reached && limit.extra_reply === "ready" ? (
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
                  {t(meter ? "tokenLimit.change" : "tokenLimit.set")}
                </Button>
                {meter?.reached && limit.extra_reply === "available" ? (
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
            </>
          ) : null}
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
