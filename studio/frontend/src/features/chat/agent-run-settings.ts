// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { useMemo } from "react";
import { taskModelSelection } from "@/features/scheduled-tasks/task-model-pick";
import { connectionModelLabel } from "./claude-agent";
import {
  type ExternalProviderConfig,
  isExternalModelId,
  parseExternalModelId,
} from "./external-providers";
import { type ProviderCapabilities, getProviderCapabilities } from "./provider-capabilities";
import { useChatRuntimeStore } from "./stores/chat-runtime-store";
import { useExternalProvidersStore } from "./stores/external-providers-store";

export interface AgentRunSettings {
  /** The id its settings are remembered under. */
  model: string;
  label: string;
  isExternalModel: boolean;
  providerCapabilities: ProviderCapabilities | null;
  activeExternalProvider: ExternalProviderConfig | null;
  externalProviderType: string | null;
}

/** What Run settings edits for the agent when its model is not the one Chat has loaded; null leaves it to Chat's. */
export function useAgentRunSettings(agentModel: string | null): AgentRunSettings | null {
  const chatModel = useChatRuntimeStore((state) => state.params.checkpoint);
  const providers = useExternalProvidersStore((state) => state.providers);
  return useMemo(() => {
    if (!agentModel) return null;
    if (!isExternalModelId(agentModel)) {
      const { id } = taskModelSelection(agentModel);
      if (id.toLowerCase() === chatModel?.toLowerCase()) return null;
      return {
        model: id,
        label: id.split("/").pop() ?? id,
        isExternalModel: false,
        providerCapabilities: null,
        activeExternalProvider: null,
        externalProviderType: null,
      };
    }
    const chosen = parseExternalModelId(agentModel);
    const provider = providers.find((one) => one.id === chosen?.providerId) ?? null;
    const name = chosen?.modelId ?? agentModel;
    return {
      model: agentModel,
      label: provider ? connectionModelLabel(provider.providerType, name) : name,
      isExternalModel: true,
      providerCapabilities: getProviderCapabilities(provider?.providerType, provider?.apiType, name, provider?.baseUrl),
      activeExternalProvider: provider,
      externalProviderType: provider?.providerType ?? null,
    };
  }, [agentModel, chatModel, providers]);
}
