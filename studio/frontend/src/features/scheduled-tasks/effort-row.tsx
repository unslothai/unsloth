// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { type ReactElement, useMemo } from "react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import {
  type ExternalProviderConfig,
  buildExternalModelId,
  externalReasoningTakesEffort,
  getExternalReasoningCapabilities,
  useExternalProvidersStore,
} from "@/features/chat";
import { ThinkingNote } from "@/features/chat/components/thinking-note";
import { useLoadedThinking } from "@/features/chat/hooks/use-loaded-thinking";
import {
  type ModelThinking,
  THINKING_LEVELS,
  type ThinkingLevel,
  closestThinkingLevel,
  isThinkingLevel,
  thinkingLevelLabel,
  thinkingLevelsOf,
} from "@/features/chat/thinking-levels";
import { type TranslationKey, useT } from "@/i18n";
import type { TaskReasoningEffort } from "./api";
import { BARE_SELECT, Row } from "./schedule-fields";
import { taskModelSelection } from "./task-model-pick";

const DEFAULT_EFFORT = "__default__";
const NOTE = "-mt-2 px-5 pb-3 text-ui-13 text-muted-foreground";
// Saved by tasks made before named levels; still shown and run for them.
const RELATIVE_LABELS: Partial<Record<TaskReasoningEffort, TranslationKey>> = {
  lowest: "scheduledTasks.form.reasoningLowest",
  highest: "scheduledTasks.form.reasoningHighest",
};

/** A connection's level as the Chat composer names it (formatReasoningEffortLabel). */
function levelLabel(level: TaskReasoningEffort, modelId: string | undefined): string {
  if (level === "max") return "Max";
  if (level === "xhigh") {
    const normalized = modelId?.trim().toLowerCase() ?? "";
    return normalized.startsWith("claude-opus-4-6") || normalized.startsWith("claude-sonnet-4-6")
      ? "Max"
      : "Extra High";
  }
  return level.charAt(0).toUpperCase() + level.slice(1);
}

type ConnectionChoice = { id: string; modelId: string; provider: ExternalProviderConfig };

export function useTaskConnection(model: string | null): ConnectionChoice | undefined {
  const providers = useExternalProvidersStore((state) => state.providers);
  const connectionsEnabled = useExternalProvidersStore((state) => state.connectionsEnabled);
  return useMemo(() => {
    if (model === null || !connectionsEnabled) return undefined;
    for (const provider of providers) {
      for (const modelId of provider.models) {
        const id = buildExternalModelId(provider.id, modelId);
        if (id === model) return { id, modelId, provider };
      }
    }
    return undefined;
  }, [model, providers, connectionsEnabled]);
}

type EffortMenu = {
  thinking: ModelThinking | null;
  levels: readonly ThinkingLevel[];
  model: string;
  connection: boolean;
};

function effortMenu(
  connection: ConnectionChoice | undefined,
  loaded: (ModelThinking & { model: string }) | null,
): EffortMenu | null {
  if (!connection) {
    const levels = loaded?.thinks && loaded.levels.length > 0 ? loaded.levels : THINKING_LEVELS;
    return { thinking: loaded, levels, model: loaded?.model ?? "", connection: false };
  }
  const { provider, modelId } = connection;
  const caps = getExternalReasoningCapabilities(provider.providerType, modelId, {
    id: provider.id,
    isReasoningProvider: provider.isReasoningModel === true,
    baseUrl: provider.baseUrl ?? null,
    apiType: provider.apiType,
    reasoningConfig: provider.reasoningConfig,
  });
  if (!externalReasoningTakesEffort(caps)) return null;
  const levels = thinkingLevelsOf(caps.reasoningEffortLevels as readonly string[]);
  return {
    thinking: { thinks: true, canTurnOff: caps.supportsReasoningOff, levels },
    levels,
    model: modelId,
    connection: true,
  };
}

function useEffortMenu(model: string | null): EffortMenu | null {
  const connection = useTaskConnection(model);
  const loaded = useLoadedThinking();
  return effortMenu(
    connection,
    loaded && (model === null || taskModelSelection(model).id === loaded.model) ? loaded : null,
  );
}

function shownEffort(menu: EffortMenu | null, chosen: TaskReasoningEffort | null): TaskReasoningEffort | null {
  if (chosen === null || !menu?.connection) return chosen;
  const offered = chosen === "off" ? menu.thinking?.canTurnOff : menu.levels.includes(chosen as ThinkingLevel);
  return offered ? chosen : null;
}

/** What the model can use of a saved choice: null when it does not offer it. */
export function useTaskEffort(
  model: string | null,
  chosen: TaskReasoningEffort | null,
): TaskReasoningEffort | null {
  return shownEffort(useEffortMenu(model), chosen);
}

/** False for a connected model with no effort levels to choose. */
export function useTakesEffort(model: string | null): boolean {
  return useEffortMenu(model) !== null;
}

type EffortProps = {
  id?: string;
  model: string | null;
  value: TaskReasoningEffort | null;
  onChange: (effort: TaskReasoningEffort | null) => void;
  disabled?: boolean;
  defaultLabel?: string;
};

export function EffortSelect({
  id,
  model,
  value,
  onChange,
  disabled,
  defaultLabel,
  className,
}: EffortProps & { className?: string }): ReactElement | null {
  const t = useT();
  const menu = useEffortMenu(model);
  if (!menu) return null;
  const effort = shownEffort(menu, value);
  const offUnavailable = menu.thinking != null && (!menu.thinking.thinks || !menu.thinking.canTurnOff);
  return (
    <Select
      value={effort ?? DEFAULT_EFFORT}
      onValueChange={(value) =>
        onChange(value === DEFAULT_EFFORT ? null : (value as TaskReasoningEffort))
      }
      disabled={disabled}
    >
      <SelectTrigger id={id} className={className} aria-label={t("scheduledTasks.form.reasoning")}>
        <SelectValue />
      </SelectTrigger>
      <SelectContent align="end" className="pill-menu">
        <SelectItem value={DEFAULT_EFFORT}>{defaultLabel ?? t("scheduledTasks.form.reasoningDefault")}</SelectItem>
        <SelectItem value="off" disabled={offUnavailable && effort !== "off"}>
          {t("thinkingLevels.off")}
        </SelectItem>
        {effort && RELATIVE_LABELS[effort] && (
          <SelectItem value={effort}>{t(RELATIVE_LABELS[effort])}</SelectItem>
        )}
        {isThinkingLevel(effort) && !menu.levels.includes(effort) && (
          <SelectItem value={effort}>
            {t("thinkingLevels.usesLevel", {
              level: thinkingLevelLabel(effort),
              closest: thinkingLevelLabel(closestThinkingLevel(effort, menu.levels)),
            })}
          </SelectItem>
        )}
        {menu.levels.map((choice) => (
          <SelectItem key={choice} value={choice}>
            {levelLabel(choice, menu.connection ? menu.model : undefined)}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}

/** `note` stands in for the one about the model's levels, and only while they are unknown; null shows none. */
export function EffortRow({ note, ...props }: EffortProps & { note?: string | null }): ReactElement | null {
  const t = useT();
  const menu = useEffortMenu(props.model);
  if (!menu) return null;
  return (
    <div>
      <Row id={props.id} label={t("scheduledTasks.form.reasoning")}>
        <EffortSelect {...props} className={BARE_SELECT} />
      </Row>
      {note === undefined ? (
        <ThinkingNote thinking={menu.thinking} model={menu.model} className={NOTE} />
      ) : note && menu.thinking === null ? (
        <p className={NOTE}>{note}</p>
      ) : null}
    </div>
  );
}
