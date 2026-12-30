// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { Button } from "@/components/ui/button";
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
import "@/i18n/en/surfaces";
import { resumesThought } from "@/features/model-picker";
import { isNpuModelId } from "@/features/npu";
import { translate, useT } from "@/i18n";
import { toast } from "@/lib/toast";
import { cn } from "@/lib/utils";
import { useAuiState } from "@assistant-ui/react";
import { type FC, type ReactNode, useState } from "react";
import { isExternalModelId } from "../external-providers";
import { formatTokenCount } from "../lib/context-usage-bar-state";
import { useChatRuntimeStore } from "../stores/chat-runtime-store";
import {
  requestThreadCompaction,
  useCompactRequestStore,
} from "../stores/compact-request-store";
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
import { isThreadIncognito } from "../utils/chat-history-storage";
import {
  chatAutoCompactPercent,
  modelAutoCompactPercent,
} from "../utils/local-request-fields";

const INHERIT = "inherit";

function requestCompactionNow(threadId: string): void {
  const runtime = useChatRuntimeStore.getState();
  if (runtime.incognito || isThreadIncognito(threadId)) {
    toast.info(translate("chatComposer.toast.temporaryNotCompacted"));
    return;
  }
  if (
    !isExternalModelId(runtime.params.checkpoint) &&
    (!runtime.supportsTools ||
      !(
        resumesThought({
          loadedIsGguf: runtime.loadedIsGguf,
          loadedIsMlx: runtime.loadedIsMlx,
          activeGgufVariant: runtime.activeGgufVariant,
          activeNativePathToken: runtime.activeNativePathToken,
          checkpoint: runtime.params.checkpoint,
        }) || isNpuModelId(runtime.params.checkpoint)
      ))
  ) {
    toast.info(translate("chatMenu.compactUnsupported"));
    return;
  }
  requestThreadCompaction(threadId);
}

const GHOST_TRIGGER =
  "h-7 data-[size=sm]:h-7 w-auto gap-1 rounded-lg border-transparent bg-transparent ps-3 pe-2 py-0 shadow-none dark:bg-transparent hover:bg-accent dark:hover:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] focus-visible:bg-accent dark:focus-visible:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] data-[state=open]:bg-accent dark:data-[state=open]:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))]";

export const AutoCompactControl: FC<{
  id: string;
  value: number | undefined;
  inherited: number | undefined;
  inheritedLabel: string;
  window?: number | null;
  used?: number | null;
  onChange: (percent: number | undefined, final: boolean) => void;
  footer?: ReactNode;
  className?: string;
  showLabel?: boolean;
  status?: ReactNode;
}> = ({
  id,
  value,
  inherited,
  inheritedLabel,
  window,
  used,
  onChange,
  footer,
  className,
  showLabel = true,
  status,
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
  const label = (percent: number) =>
    window && window > 1
      ? formatTokenCount(promptTriggerTokens(window, percent))
      : `${percent}%`;
  return (
    <div
      className={cn("grid gap-[max(8px,var(--spacing)*2)]", className)}
      data-slot="auto-compact-control"
    >
      <div
        className={cn(
          "flex gap-3",
          showLabel
            ? "items-center justify-between"
            : "items-start justify-end",
        )}
      >
        {showLabel ? (
          <Tooltip>
            <TooltipTrigger asChild={true}>
              <label htmlFor={id} className="cursor-default text-sm">
                {t("context.autoCompact.title")}
              </label>
            </TooltipTrigger>
            <TooltipContent
              side="top"
              align="start"
              className="max-w-56 text-balance"
            >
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
            className={
              showLabel ? cn(GHOST_TRIGGER, "-me-2") : "w-auto min-w-28"
            }
            aria-label={t("context.autoCompact.title")}
          >
            <SelectValue>
              {selected === undefined ? inheritedLabel : label(selected)}
            </SelectValue>
          </SelectTrigger>
          <SelectContent align="end">
            <SelectItem value={INHERIT}>{inheritedLabel}</SelectItem>
            {choices.map((percent) => {
              const now =
                window &&
                window > 1 &&
                typeof used === "number" &&
                used >= promptTriggerTokens(window, percent);
              return (
                <SelectItem key={percent} value={String(percent)}>
                  <span className={cn(now && "text-muted-foreground")}>
                    {label(percent)}
                  </span>
                  {now ? (
                    <span className="ms-3 text-muted-foreground/70">
                      {t("context.autoCompact.wouldCompactNow")}
                    </span>
                  ) : null}
                </SelectItem>
              );
            })}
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
        className={
          showLabel
            ? "[--slider-thumb-size:calc(0.875rem*var(--ui-space-scale,1))]"
            : undefined
        }
        thumbValueText={(percent) =>
          window && window > 1
            ? `${label(percent)} (${percent}%)`
            : label(percent)
        }
      />
      {status}
      {footer}
    </div>
  );
};

export const ChatAutoCompact: FC<{
  window: number | null;
  connectionPercent?: number;
  compactAt?: number | null;
  used?: number | null;
}> = ({ window, connectionPercent, compactAt, used }) => {
  const t = useT();
  const threadId = useChatRuntimeStore((s) => s.activeThreadId);
  const hasMessages = useAuiState(({ thread }) => thread.messages.length > 0);
  const running = useAuiState(({ thread }) => thread.isRunning);
  const compactPending = useCompactRequestStore((s) =>
    threadId === null ? false : s.requested[threadId] === true,
  );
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
      status={
        typeof compactAt === "number" && compactAt > 0 ? (
          <div className="flex items-center justify-between gap-3 text-xs text-muted-foreground">
            <span>
              {typeof used === "number" && compactAt - used > 0
                ? t("context.autoCompact.untilCompact", {
                    tokens: formatTokenCount(compactAt - used),
                  })
                : t("context.autoCompact.compactsNext")}
            </span>
            <Button
              type="button"
              variant="secondary"
              disabled={compactPending || running || !threadId || !hasMessages}
              onClick={() => {
                if (threadId) requestCompactionNow(threadId);
              }}
              className="h-7 shrink-0 rounded-lg pt-0 pb-0.5 bg-[rgb(0_0_0_/_calc(0.08*var(--contrast-wash-gain,1)))] px-3 text-xs font-medium text-foreground hover:bg-[rgb(0_0_0_/_calc(0.13*var(--contrast-wash-gain,1)))] disabled:opacity-40 dark:bg-[rgb(255_255_255_/_calc(0.1*var(--contrast-wash-gain,1)))] dark:hover:bg-[rgb(255_255_255_/_calc(0.16*var(--contrast-wash-gain,1)))]"
            >
              {t("context.autoCompact.compact")}
            </Button>
          </div>
        ) : null
      }
      value={scope === "model" ? modelPercent : own}
      inherited={inherited}
      inheritedLabel={
        inherited === undefined
          ? t("context.autoCompact.auto")
          : t("context.autoCompact.inherited", { value: tokens(inherited) })
      }
      window={window}
      used={used}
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
              className={cn(GHOST_TRIGGER, "-me-2 text-xs")}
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
