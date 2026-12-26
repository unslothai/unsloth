// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import { authFetch } from "@/features/auth";
import { translate } from "@/i18n";
import { readFastApiError } from "@/lib/format-fastapi-error";
import { create } from "zustand";
import {
  type ImportedCommand,
  createCommandGate,
} from "../utils/command-approval-gate";
import { DATA_DESIGNER_API_BASE } from "./packages";

type CommandPrompt = {
  commands: ImportedCommand[];
  answer: (run: boolean) => void;
};

export const useCommandPrompt = create<CommandPrompt | null>(() => null);

function askToRun(commands: ImportedCommand[]): Promise<boolean> {
  useCommandPrompt.getState()?.answer(false);
  return new Promise((resolve) => {
    useCommandPrompt.setState(
      {
        commands,
        answer: (run) => {
          useCommandPrompt.setState(null, true);
          resolve(run);
        },
      },
      true,
    );
  });
}

export function postCommandApproval(body: {
  // biome-ignore lint/style/useNamingConvention: api schema
  mcp_providers?: Record<string, unknown>[];
  approve?: string[];
}): Promise<Response> {
  return authFetch(`${DATA_DESIGNER_API_BASE}/mcp/approve`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export const commandGate = createCommandGate({
  ask: askToRun,
  approve: async (approve) => {
    const response = await postCommandApproval({ approve });
    if (!response.ok) {
      throw new Error(await readFastApiError(response, "Request failed."));
    }
  },
  refusal: () => translate("recipeCommand.refused"),
});
