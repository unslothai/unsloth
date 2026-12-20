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
import { type FC, type ReactNode, useState } from "react";
import { formatTokenCount } from "../lib/context-usage-bar-state";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  AUTO_COMPACT_PERCENT_DEFAULT,
  AUTO_COMPACT_PERCENT_MIN,
  AUTO_COMPACT_PERCENT_PRESETS,
  AUTO_COMPACT_PERCENT_STEP,
  AUTO_COMPACT_PROMPT_SHARE_MAX,
  effectiveAutoCompactPercent,
  normalizeAutoCompactPercent,
  promptTriggerTokens,
} from "../utils/auto-compaction";
import {
  chatAutoCompactPercent,
  modelAutoCompactPercent,
} from "../utils/local-request-fields";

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
  /** `final` is false while the slider drags and true once a value is chosen. */
  onChange: (percent: number | undefined, final: boolean) => void;
  footer?: ReactNode;
  className?: string;
  /** Off where the surrounding row already names the setting. */
  showLabel?: boolean;
  /** Off where the surrounding row already describes the setting. */
  showHelp?: boolean;
}> = ({
  id,
  value,
  inherited,
  inheritedLabel,
  window,
  onChange,
  footer,
  className,
  showLabel = true,
  showHelp = true,
}) => {
  const t = useT();
  // The dragged value, until release: a caller that saves only final values still moves the thumb.
  const [draft, setDraft] = useState<number | undefined>(undefined);
  const selected = draft ?? value;
  const effective = selected ?? inherited;
  const sliderValue = Math.min(
    effective ?? AUTO_COMPACT_PERCENT_DEFAULT,
    AUTO_COMPACT_PROMPT_SHARE_MAX,
  );
  const choices: number[] = [...AUTO_COMPACT_PERCENT_PRESETS];
  if (selected !== undefined && !choices.includes(selected))
    choices.push(selected);
  choices.sort((a, b) => b - a);
  // A known window names each choice by the prompt size it compacts at; without one, by share.
  const label = (percent: number) =>
    window && window > 1
      ? formatTokenCount(promptTriggerTokens(window, percent))
      : `${percent}%`;
  return (
    <div
      className={cn("grid gap-2", className)}
      data-slot="auto-compact-control"
    >
      <div
        className={cn(
          "flex items-start gap-3",
          showLabel ? "justify-between" : "justify-end",
        )}
      >
        {showLabel ? (
          <label htmlFor={id} className="text-sm">
            {t("context.autoCompact.title")}
          </label>
        ) : null}
        <Select
          value={selected === undefined ? INHERIT : String(selected)}
          onValueChange={(next) =>
            onChange(next === INHERIT ? undefined : Number(next), true)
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
        onValueChange={([percent]) => {
          setDraft(percent);
          onChange(percent, false);
        }}
        onValueCommit={([percent]) => {
          setDraft(undefined);
          onChange(percent, true);
        }}
        aria-label={t("context.autoCompact.title")}
        thumbValueText={(percent) =>
          window && window > 1
            ? `${label(percent)} (${percent}%)`
            : label(percent)
        }
      />
      {showHelp ? (
        <p className="text-xs leading-snug text-balance text-muted-foreground">
          {t("context.autoCompact.help")}
        </p>
      ) : null}
      {footer}
    </div>
  );
};

/** The chat popover's control: this chat's own value over the connection's and the default. */
export const ChatAutoCompact: FC<{
  window: number | null;
  /** A cloud connection's own percent, between this chat's and the default. */
  connectionPercent?: number;
}> = ({ window, connectionPercent }) => {
  const t = useT();
  const own = useChatRuntimeStore((s) =>
    normalizeAutoCompactPercent(chatAutoCompactPercent(s, s.activeThreadId)),
  );
  const model = useChatRuntimeStore((s) => s.params.checkpoint);
  const modelPercent = useChatRuntimeStore((s) =>
    modelAutoCompactPercent(s, s.params.checkpoint),
  );
  const defaultPercent = useChatRuntimeStore((s) =>
    effectiveAutoCompactPercent(s.autoCompactPercent),
  );
  const setOwn = useChatRuntimeStore((s) => s.setChatAutoCompactPercent);
  const setModelDefault = useChatRuntimeStore(
    (s) => s.setModelAutoCompactPercent,
  );
  const inherited = effectiveAutoCompactPercent(
    modelPercent,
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
          : t("context.autoCompact.inherited", {
              value:
                window && window > 1
                  ? formatTokenCount(promptTriggerTokens(window, inherited))
                  : `${inherited}%`,
            })
      }
      window={window}
      onChange={(percent, final) => setOwn(percent ?? null, { persist: final })}
      footer={
        <div className="flex items-center justify-between gap-3 text-xs text-muted-foreground">
          <span>{t("context.autoCompact.thisChat")}</span>
          {model && own !== undefined && own !== inherited ? (
            <button
              type="button"
              onClick={() => setModelDefault(model, own)}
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
