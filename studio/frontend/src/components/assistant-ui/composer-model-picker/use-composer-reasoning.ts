// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import "@/i18n/en/surfaces";
import { parseExternalModelId } from "@/features/chat/external-providers";
import {
  clampReasoningEffortToLevels,
  getExternalReasoningCapabilities,
  kimiSearchExcludesThinking,
  modelCatalogVersion,
  providerSupportsFastMode,
  subscribeModelCatalog,
} from "@/features/chat/provider-capabilities";
import {
  type ReasoningEffort,
  useChatRuntimeStore,
} from "@/features/chat/stores/chat-runtime-store";
import {
  type ComparePaneKey,
  useCompareReasoningStore,
} from "@/features/chat/stores/compare-reasoning-store";
import { setCompareThinking } from "@/features/chat/stores/compare-settings-store";
import { useExternalProvidersStore } from "@/features/chat/stores/external-providers-store";
import { preserveToRestore } from "@/features/chat/lib/reasoning-prefix";
import { applyQwenThinkingParams } from "@/features/chat/utils/qwen-params";
import { useT } from "@/i18n";
import { useEffect, useSyncExternalStore } from "react";
import {
  OFF_LEVEL,
  type SliderLevel,
  isThinkingOffLevel,
  localizedEffortLabel,
  mayThinkWithTools,
  sliderLevels,
  sliderValue,
} from "./picker-model";

export interface ComposerReasoning {
  disabled: boolean;
  supportsReasoning: boolean;
  isEffort: boolean;
  lockedOn: boolean;
  levels: SliderLevel[];
  value: string;
  setValue: (value: string) => void;
  enabled: boolean;
  setEnabled: (next: boolean) => void;
  /** Back to an earlier level, "on" or "off", with Preserve thinking as it was. */
  restore: (option: string, preserve: boolean | null) => void;
  supportsPreserve: boolean;
  supportsFast: boolean;
  codexFast: boolean;
  fast: boolean;
  setFast: (next: boolean) => void;
  preserve: boolean;
  setPreserve: (next: boolean) => void;
  thinksWithTools: boolean;
  chipLabel: string | null;
}

export interface ComposerReasoningPane {
  key: ComparePaneKey;
  pairId: string;
  id: string;
}

export function useComposerReasoning(
  pane?: ComposerReasoningPane | null,
): ComposerReasoning {
  const runtimeModelLoaded = useChatRuntimeStore(
    (s) => !!s.params.checkpoint && !s.modelLoading,
  );
  const runtimeCheckpoint = useChatRuntimeStore((s) => s.params.checkpoint);
  const checkpoint = pane ? pane.id : runtimeCheckpoint;
  const paneReasoning = useCompareReasoningStore((s) =>
    pane ? s.byPair[pane.pairId]?.[pane.key] : undefined,
  );
  const storedCaps = useCompareReasoningStore((s) => (pane ? s.capsByPane[pane.key] : undefined));
  const setPaneCaps = useCompareReasoningStore((s) => s.setCaps);
  const setPaneModel = useCompareReasoningStore((s) => s.setModel);
  const supportsReasoning = useChatRuntimeStore((s) => s.supportsReasoning);
  const reasoningAlwaysOn = useChatRuntimeStore((s) => s.reasoningAlwaysOn);
  const reasoningEnabled = useChatRuntimeStore((s) => s.reasoningEnabled);
  const setReasoningEnabled = useChatRuntimeStore((s) => s.setReasoningEnabled);
  const reasoningStyle = useChatRuntimeStore((s) => s.reasoningStyle);
  const reasoningEffort = useChatRuntimeStore((s) => s.reasoningEffort);
  const supportsReasoningOff = useChatRuntimeStore(
    (s) => s.supportsReasoningOff,
  );
  const reasoningEffortLevels = useChatRuntimeStore(
    (s) => s.reasoningEffortLevels,
  );
  const reasoningEffortDefault = useChatRuntimeStore(
    (s) => s.reasoningEffortDefault,
  );
  const setReasoningEffort = useChatRuntimeStore((s) => s.setReasoningEffort);
  const toolsEnabled = useChatRuntimeStore((s) => s.toolsEnabled);
  const setToolsEnabled = useChatRuntimeStore((s) => s.setToolsEnabled);
  const supportsPreserve = useChatRuntimeStore(
    (s) => s.supportsPreserveThinking,
  );
  const preserve = useChatRuntimeStore((s) => s.preserveThinking);
  const setPreserveThinking = useChatRuntimeStore((s) => s.setPreserveThinking);
  const providers = useExternalProvidersStore((s) => s.providers);

  useSyncExternalStore(subscribeModelCatalog, modelCatalogVersion);

  const paneKey = pane?.key;
  const paneId = pane?.id;
  const paneLoaded =
    paneKey != null && runtimeModelLoaded && runtimeCheckpoint === paneId;
  useEffect(() => {
    if (paneKey) setPaneModel(paneKey, paneId ?? "");
  }, [paneKey, paneId, setPaneModel]);
  useEffect(() => {
    if (!(paneKey && paneId && paneLoaded)) return;
    setPaneCaps(paneKey, {
      forId: paneId,
      supportsReasoning,
      reasoningAlwaysOn,
      reasoningStyle,
      supportsReasoningOff,
      reasoningEffortLevels,
      reasoningEffortDefault,
    });
  }, [
    paneKey,
    paneId,
    paneLoaded,
    setPaneCaps,
    supportsReasoning,
    reasoningAlwaysOn,
    reasoningStyle,
    supportsReasoningOff,
    reasoningEffortLevels,
    reasoningEffortDefault,
  ]);
  const paneCaps =
    pane && storedCaps?.forId === pane.id ? storedCaps : null;

  const externalSelection = parseExternalModelId(checkpoint);
  const provider =
    externalSelection != null
      ? providers.find((p) => p.id === externalSelection.providerId)
      : undefined;
  const isKimiExternal = kimiSearchExcludesThinking(
    provider?.providerType,
    externalSelection?.modelId,
  );
  const caps =
    externalSelection != null
      ? getExternalReasoningCapabilities(
          provider?.providerType,
          externalSelection.modelId,
          {
            id: provider?.id,
            isReasoningProvider: provider?.isReasoningModel === true,
            baseUrl: provider?.baseUrl ?? null,
            apiType: provider?.apiType,
            reasoningConfig: provider?.reasoningConfig,
          },
        )
      : null;
  const localCaps = pane && !paneLoaded ? paneCaps : null;
  const known = !pane || caps != null || paneLoaded || localCaps != null;
  const style = caps?.reasoningStyle ?? localCaps?.reasoningStyle ?? reasoningStyle;
  const alwaysOn =
    caps?.reasoningAlwaysOn ?? localCaps?.reasoningAlwaysOn ?? reasoningAlwaysOn;
  const supportsOff =
    caps?.supportsReasoningOff ?? localCaps?.supportsReasoningOff ?? supportsReasoningOff;
  const ladder =
    caps?.reasoningEffortLevels ?? localCaps?.reasoningEffortLevels ?? reasoningEffortLevels;
  const supports = known
    ? (caps?.supportsReasoning ?? localCaps?.supportsReasoning ?? supportsReasoning)
    : false;
  const chosenEnabled = paneReasoning?.enabled ?? reasoningEnabled;
  const chosenEffort = paneReasoning?.effort ?? reasoningEffort;
  const lockedOn = supports && (alwaysOn || !supportsOff);
  const enabled = lockedOn ? true : chosenEnabled;
  const effort =
    ladder.length > 0
      ? clampReasoningEffortToLevels(
          chosenEffort,
          ladder,
          caps ? caps.fallbackEffort : localCaps ? (localCaps.reasoningEffortDefault ?? null) : reasoningEffortDefault,
        )
      : chosenEffort;
  const isEffort =
    supports &&
    (style === "reasoning_effort" || style === "enable_thinking_effort");
  const offStop = isEffort && supportsOff && !lockedOn;
  const t = useT();
  const effortText = (level: string) =>
    localizedEffortLabel(t, level, externalSelection?.modelId);
  const levels = isEffort
    ? sliderLevels(ladder, offStop, externalSelection?.modelId).map(
        (level) => ({ ...level, label: effortText(level.value) }),
      )
    : [];
  const value = sliderValue(enabled, effort, offStop);

  const turnOn = (nextEffort?: ReasoningEffort, nextPreserve?: boolean) => {
    if (pane) {
      setCompareThinking(pane.pairId, pane.key, {
        enabled: true,
        ...(nextEffort !== undefined ? { effort: nextEffort } : {}),
      });
      if (isKimiExternal && toolsEnabled) setToolsEnabled(false, { persist: false });
      return;
    }
    applyQwenThinkingParams(true, () => {
      if (nextEffort !== undefined) setReasoningEffort(nextEffort);
      setReasoningEnabled(true);
      if (nextPreserve !== undefined) setPreserveThinking(nextPreserve);
      if (isKimiExternal && toolsEnabled) setToolsEnabled(false, { persist: false });
    });
  };
  const turnOff = () => {
    if (pane) {
      setCompareThinking(pane.pairId, pane.key, { enabled: false });
      return;
    }
    applyQwenThinkingParams(false, () => setReasoningEnabled(false));
  };

  const setValue = (next: string) => {
    if (next === OFF_LEVEL) {
      turnOff();
      return;
    }
    turnOn(next as ReasoningEffort);
  };
  const setEnabled = (next: boolean) => {
    if (lockedOn) return;
    if (next) turnOn();
    else turnOff();
  };
  const restore = (option: string, nextPreserve: boolean | null) => {
    if (option === "off") {
      if (!lockedOn) turnOff();
      return;
    }
    turnOn(
      option === "on" ? undefined : (option as ReasoningEffort),
      supportsPreserve && !isThinkingOffLevel(option)
        ? preserveToRestore(nextPreserve, preserve)
        : undefined,
    );
  };
  const codexFast = provider?.providerType === "openai_codex";
  const fast = useChatRuntimeStore((s) =>
    codexFast ? s.codexFastMode : s.params.fastMode === true,
  );
  const supportsFast =
    !pane &&
    provider != null &&
    providerSupportsFastMode(provider.providerType, externalSelection?.modelId);
  const setFast = (next: boolean) => {
    const store = useChatRuntimeStore.getState();
    if (codexFast) store.setCodexFastMode(next);
    else store.setParams({ ...store.params, fastMode: next });
  };
  const thinkingOff = supports && (isEffort ? isThinkingOffLevel(value) : !enabled);
  const setPreserve = (next: boolean) => {
    if (next && (externalSelection === null || thinkingOff)) {
      applyQwenThinkingParams(true, () => {
        if (effort === "none") {
          setReasoningEffort(clampReasoningEffortToLevels("medium", ladder));
        }
        setPreserveThinking(true);
        setReasoningEnabled(true);
      });
    } else {
      setPreserveThinking(next);
    }
  };

  const thinksWithTools =
    externalSelection === null && thinkingOff && mayThinkWithTools(checkpoint);

  // Not while loading: the store still holds the previous model's reasoning until the new one lands.
  const modelLoaded = pane ? known : runtimeModelLoaded;
  const chipLabel =
    supports && modelLoaded
      ? isEffort
        ? value === OFF_LEVEL
          ? null
          : effortText(value)
        : enabled
          ? t("composerModelPicker.chip.thinking")
          : null
      : null;

  return {
    disabled: !modelLoaded,
    supportsReasoning: supports,
    isEffort,
    lockedOn,
    levels,
    value,
    setValue,
    enabled,
    setEnabled,
    restore,
    supportsPreserve: !pane && supportsPreserve,
    codexFast,
    supportsFast,
    fast,
    setFast,
    preserve: preserve && !thinkingOff,
    setPreserve,
    thinksWithTools,
    chipLabel,
  };
}
