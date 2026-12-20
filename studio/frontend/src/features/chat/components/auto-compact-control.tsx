// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import type { FC, ReactNode } from "react";
import { formatTokenCountFull } from "../lib/context-usage-bar-state";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  AUTO_COMPACT_PERCENT_DEFAULT,
  AUTO_COMPACT_PERCENT_MIN,
  AUTO_COMPACT_PERCENT_PRESETS,
  AUTO_COMPACT_PERCENT_STEP,
  AUTO_COMPACT_PROMPT_SHARE_MAX,
  effectiveAutoCompactPercent,
  localCompactionTrigger,
  normalizeAutoCompactPercent,
  promptTriggerTokens,
} from "../utils/auto-compaction";
import { chatAutoCompactPercent } from "../utils/local-request-fields";

const INHERIT = "inherit";

/** "Auto-compact at": a preset menu and a slider over the same percent; unset follows `inherited`. */
export const AutoCompactControl: FC<{
  id: string;
  value: number | undefined;
  /** What an unset value resolves to (the default, or a connection's); undefined is Auto. */
  inherited: number | undefined;
  /** Name of the unset option: "Auto", or "Default · 75%". */
  inheritedLabel: string;
  window?: number | null;
  used?: number | null;
  /** Where Auto compacts when nothing above it sets a percent. */
  autoTrigger?: number | null;
  onChange: (percent: number | undefined) => void;
  footer?: ReactNode;
  className?: string;
  /** Off where the surrounding row already names the setting. */
  showLabel?: boolean;
}> = ({
  id,
  value,
  inherited,
  inheritedLabel,
  window,
  used,
  autoTrigger,
  onChange,
  footer,
  className,
  showLabel = true,
}) => {
  const t = useT();
  const effective = value ?? inherited;
  const sliderValue = Math.min(
    effective ?? AUTO_COMPACT_PERCENT_DEFAULT,
    AUTO_COMPACT_PROMPT_SHARE_MAX,
  );
  const trigger =
    window && window > 1
      ? effective !== undefined
        ? promptTriggerTokens(window, effective)
        : (autoTrigger ?? null)
      : null;
  const choices: number[] = [...AUTO_COMPACT_PERCENT_PRESETS];
  if (value !== undefined && !choices.includes(value)) choices.push(value);
  choices.sort((a, b) => b - a);
  const label = (percent: number) => `${percent}%`;
  return (
    <div
      className={cn("grid gap-2", className)}
      data-slot="auto-compact-control"
    >
      <div
        className={cn(
          "flex items-center gap-3",
          showLabel ? "justify-between" : "justify-end",
        )}
      >
        {showLabel ? (
          <label htmlFor={id} className="text-sm">
            {t("context.autoCompact.title")}
          </label>
        ) : null}
        <Select
          value={value === undefined ? INHERIT : String(value)}
          onValueChange={(next) =>
            onChange(next === INHERIT ? undefined : Number(next))
          }
        >
          <SelectTrigger
            id={id}
            size="sm"
            className="w-auto min-w-28"
            aria-label={t("context.autoCompact.title")}
          >
            <SelectValue />
          </SelectTrigger>
          <SelectContent align="end">
            <SelectItem value={INHERIT}>{inheritedLabel}</SelectItem>
            {choices.map((percent) => (
              <SelectItem key={percent} value={String(percent)}>
                {label(percent)}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </div>
      <Slider
        min={AUTO_COMPACT_PERCENT_MIN}
        max={AUTO_COMPACT_PROMPT_SHARE_MAX}
        step={AUTO_COMPACT_PERCENT_STEP}
        value={[sliderValue]}
        onValueChange={([percent]) => onChange(percent)}
        aria-label={t("context.autoCompact.title")}
        thumbValueText={(percent) => label(percent)}
      />
      <p className="text-xs leading-snug text-muted-foreground">
        {trigger !== null
          ? t("context.autoCompact.trigger", {
              tokens: formatTokenCountFull(trigger),
            })
          : t("context.autoCompact.help")}
        {trigger !== null && typeof used === "number" && used >= trigger
          ? ` ${t("context.autoCompact.nextMessage")}`
          : ""}
      </p>
      {footer}
    </div>
  );
};

/** The chat popover's control: this chat's own value over the connection's and the default. */
export const ChatAutoCompact: FC<{
  window: number | null;
  used: number | null;
  /** A cloud connection's own percent, between this chat's and the default. */
  connectionPercent?: number;
  /** Where Auto compacts; a local chat derives it from the loaded window and Max tokens. */
  autoTrigger?: number | null;
}> = ({ window, used, connectionPercent, autoTrigger }) => {
  const t = useT();
  const own = useChatRuntimeStore((s) =>
    normalizeAutoCompactPercent(chatAutoCompactPercent(s, s.activeThreadId)),
  );
  const defaultPercent = useChatRuntimeStore((s) =>
    effectiveAutoCompactPercent(s.autoCompactPercent),
  );
  const maxTokens = useChatRuntimeStore((s) => s.params.maxTokens);
  const setOwn = useChatRuntimeStore((s) => s.setChatAutoCompactPercent);
  const setDefault = useChatRuntimeStore((s) => s.setAutoCompactPercent);
  const inherited = effectiveAutoCompactPercent(
    connectionPercent,
    defaultPercent,
  );
  return (
    <AutoCompactControl
      id="chat-auto-compact-at"
      className="border-t border-border/60 pt-2.5"
      value={own}
      inherited={inherited}
      inheritedLabel={
        inherited === undefined
          ? t("context.autoCompact.auto")
          : t("context.autoCompact.inherited", { value: `${inherited}%` })
      }
      window={window}
      used={used}
      autoTrigger={
        autoTrigger !== undefined
          ? autoTrigger
          : localCompactionTrigger({ contextLength: window, maxTokens })
      }
      onChange={(percent) => setOwn(percent ?? null)}
      footer={
        <div className="flex items-center justify-between gap-3 text-xs text-muted-foreground">
          <span>{t("context.autoCompact.thisChat")}</span>
          {own !== undefined && own !== defaultPercent ? (
            <button
              type="button"
              onClick={() => setDefault(own)}
              className="shrink-0 font-medium text-foreground underline-offset-2 hover:underline focus-visible:underline focus-visible:outline-none"
            >
              {t("context.autoCompact.useForNewChats")}
            </button>
          ) : null}
        </div>
      }
    />
  );
};
