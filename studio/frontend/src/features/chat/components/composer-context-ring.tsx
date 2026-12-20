// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"use client";

import "@/i18n/en/surfaces";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useT } from "@/i18n";
import { useAuiState } from "@assistant-ui/react";
import { type FC, createContext, useContext } from "react";
import {
  formatTokenCount,
  getSeverityColor,
} from "../lib/context-usage-bar-state";
import { UsageRing } from "./context-usage-bar";

/** The header meter's figures, shared so the composer ring never disagrees with it. */
export interface ComposerContextMeter {
  used: number | null;
  total: number | null;
  compactAt: number | null;
  estimated?: boolean;
}

export const ComposerContextMeterContext =
  createContext<ComposerContextMeter | null>(null);

/** A small ring left of the model name; hover names the share used and where the chat compacts. */
export const ComposerContextRing: FC = () => {
  const t = useT();
  const meter = useContext(ComposerContextMeterContext);
  // A new chat has nothing to measure yet; the ring appears with the first message.
  const hasMessages = useAuiState(({ thread }) => thread.messages.length > 0);
  if (!hasMessages || !meter || !meter.total || meter.total <= 0 || meter.used === null)
    return null;
  const { used, total, compactAt } = meter;
  const percent = Math.min(100, (used / total) * 100);
  const shown = Math.round(percent);
  const label = t("chatExtras.contextUsage.composerUsed", {
    percent: `${meter.estimated ? "~" : ""}${shown}`,
    left: `${Math.max(0, 100 - shown)}`,
  });
  return (
    <Tooltip>
      <TooltipTrigger asChild={true}>
        <button
          type="button"
          aria-label={`${t("chatExtras.contextUsage.composerTitle")}: ${label}`}
          data-slot="composer-context-ring"
          className="-me-1 flex h-7 w-5 shrink-0 items-center justify-center rounded-full text-chat-icon-fg outline-none focus-visible:ring-2 focus-visible:ring-ring [--track:rgb(0_0_0_/_calc(0.14*var(--contrast-wash-gain,1)))] dark:[--track:rgb(255_255_255_/_calc(0.2*var(--contrast-wash-gain,1)))]"
        >
          <UsageRing
            percent={percent}
            stroke={getSeverityColor(percent).stroke}
          />
        </button>
      </TooltipTrigger>
      <TooltipContent
        side="top"
        className="grid justify-items-center gap-0.5 text-center"
      >
        <span className="text-muted-foreground">
          {t("chatExtras.contextUsage.composerTitle")}
        </span>
        <span>{label}</span>
        <span>
          {t("chatExtras.contextUsage.composerTokens", {
            used: formatTokenCount(used),
            total: formatTokenCount(total),
          })}
        </span>
        {compactAt && compactAt < total ? (
          <span className="text-muted-foreground">
            {t("chatExtras.contextUsage.composerCompactsAt", {
              tokens: formatTokenCount(compactAt),
            })}
          </span>
        ) : null}
      </TooltipContent>
    </Tooltip>
  );
};
