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
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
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
  /** Off where the surrounding row already names and describes the setting. */
  showLabel?: boolean;
  /** Where the chat compacts now, named under the slider. */
  compactAt?: number | null;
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
  compactAt,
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
          // The description lives in a hover tooltip; the dotted underline says there is one.
          <Tooltip>
            <TooltipTrigger asChild={true}>
              <label
                htmlFor={id}
                className="cursor-default text-sm underline decoration-muted-foreground/60 decoration-dotted underline-offset-4"
              >
                {t("context.autoCompact.title")}
              </label>
            </TooltipTrigger>
            <TooltipContent side="top" align="start" className="max-w-56 text-balance">
              {t("context.autoCompact.help")}
            </TooltipContent>
          </Tooltip>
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
      {typeof compactAt === "number" && compactAt > 0 ? (
        <p className="text-xs leading-snug text-muted-foreground">
          {t("context.compactsAt", { tokens: formatTokenCount(compactAt) })}
        </p>
      ) : null}
      {footer}
    </div>
  );
};

/**
 * The chat popover's control. "This chat only" edits the chat's own value; "Every time for this
 * model" edits the model's default, which every chat on the model without its own value follows.
 */
export const ChatAutoCompact: FC<{
  window: number | null;
  /** A cloud connection's own percent, under the model's default. */
  connectionPercent?: number;
  compactAt?: number | null;
}> = ({ window, connectionPercent, compactAt }) => {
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
  const scope: "chat" | "model" =
    model && own === undefined && modelPercent !== undefined ? "model" : "chat";
  const below = effectiveAutoCompactPercent(connectionPercent, defaultPercent);
  const inherited = scope === "model" ? below : (modelPercent ?? below);
  const tokens = (percent: number) =>
    window && window > 1
      ? formatTokenCount(promptTriggerTokens(window, percent))
      : `${percent}%`;
  return (
    <AutoCompactControl
      id="chat-auto-compact-at"
      className="border-t border-border/60 pt-2.5"
      compactAt={compactAt}
      value={scope === "model" ? modelPercent : own}
      inherited={inherited}
      inheritedLabel={
        inherited === undefined
          ? t("context.autoCompact.auto")
          : t("context.autoCompact.inherited", { value: tokens(inherited) })
      }
      window={window}
      onChange={(percent, final) => {
        if (scope === "model" && model) {
          // 0 clears the model's default: the server merges, so a key cannot be dropped.
          setModelDefault(model, percent ?? 0);
        } else {
          setOwn(percent ?? null, { persist: final });
        }
      }}
      footer={
        <div className="flex items-center justify-between gap-3 text-xs text-muted-foreground">
          <span>{t("context.autoCompact.appliesTo")}</span>
          <Select
            value={scope}
            onValueChange={(next) => {
              if (!model) return;
              if (next === "model") {
                setModelDefault(
                  model,
                  own ?? modelPercent ?? below ?? AUTO_COMPACT_PERCENT_DEFAULT,
                );
                setOwn(null);
              } else {
                setOwn(modelPercent ?? null);
              }
            }}
          >
            <SelectTrigger
              size="sm"
              className="h-7 w-auto gap-1 px-2 text-xs"
              aria-label={t("context.autoCompact.appliesTo")}
            >
              <SelectValue />
            </SelectTrigger>
            <SelectContent align="end">
              <SelectItem value="chat">
                {t("context.autoCompact.thisChat")}
              </SelectItem>
              <SelectItem value="model" disabled={!model}>
                {t("context.autoCompact.useForNewChats")}
              </SelectItem>
            </SelectContent>
          </Select>
        </div>
      }
    />
  );
};
